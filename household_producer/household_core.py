"""
Household physics as a plain function.

``household_step`` is the body of ``HouseholdProducerModel.step`` for ONE
house, moved here so the mosaik model and the Gymnasium environment
(``students_rl.env``) run exactly the same code.  The mosaik model calls it
with ``battery_setpoint_mw=None`` (the rule-based "duilio policy"); the RL
environment passes the agent's battery setpoint for the student's house.
"""
import hashlib
import math

import numpy as np


def make_entity(eid, SolarPeakPower_MW, StorageCapacity_MWh, InitialSOC_percent,
                MaxChargePower_MW, MaxDischargePower_MW, BreakerLimit_MW=float('inf'),
                InverterType='3ph', InstallationType='3ph'):
    """Initial state of one house (``eid`` is e.g. 'HouseholdProducer_bus13')."""
    return {
        'SOC[MWh]': (InitialSOC_percent / 100.0) * StorageCapacity_MWh,
        'SolarPeakPower_MW': SolarPeakPower_MW,
        'StorageCapacity_MWh': StorageCapacity_MWh,
        'MaxChargePower_MW': MaxChargePower_MW,
        'MaxDischargePower_MW': MaxDischargePower_MW,
        'BreakerLimit_MW': BreakerLimit_MW,
        'InverterType': InverterType,
        'InstallationType': InstallationType,
        # sha256, not hash(): Python salts str hashes per process, so hash()
        # gave a different load-imbalance sequence on every run.
        'rng': np.random.default_rng(int.from_bytes(
            hashlib.sha256(eid.encode()).digest()[:4], 'little')),
        # Per-hour load imbalance state (refreshed every 3600 s)
        'load_imbalance_weights': None,
        'last_imbalance_update_time': -3600,  # force resample at t=0
        'last_pv_generation_power_mw': 0.0,
        'last_load_power_mw': 0.0,
        'last_charge_power_mw': 0.0,
        'last_curtailment_power_mw': 0.0,
        'charge_efficiency': 0.95,     # tesla powerwall 3
        'discharge_efficiency': 0.90,  # tesla powerwall 3
        'time': 0,
    }


def household_step(entity, time, inputs, last_results, time_step,
                   battery_setpoint_mw=None, step_hours_next=None):
    """Advance one house to ``time``.

    Args:
        entity: mutable per-house state dict (see HouseholdProducerModel.create).
        time: simulation time in seconds.
        inputs: mosaik-style inputs for this house, ``{attr: {src: value}}``.
            Missing attributes fall back to the last known value.
        last_results: the dict returned by the previous call for this house.
        time_step: nominal step size in seconds.
        battery_setpoint_mw: None for the rule-based policy, or a battery power
            setpoint in MW (positive = charge).
        step_hours_next: hours the setpoint will be held (used to clip it to the
            SOC limits). Defaults to ``time_step``.

    Returns:
        (step_results, next_max_adv, load_mw)
    """
    if step_hours_next is None:
        step_hours_next = time_step / 3600.0

    # =============================================================
    # 1. STATIC PARAMETERS
    # =============================================================
    peak_mw    = entity['SolarPeakPower_MW']
    cap_mwh    = entity['StorageCapacity_MWh']
    max_chg_mw = entity['MaxChargePower_MW']
    max_dch_mw = entity['MaxDischargePower_MW']
    breaker_mw = entity['BreakerLimit_MW']  # per-phase grid-draw limit

    last_results = last_results

    # =============================================================
    # 2. PHASE CONFIGURATION
    # =============================================================
    inv_type   = entity['InverterType']
    inst_type  = entity['InstallationType']
    entity_rng = entity['rng']

    _phase_count = {'1ph': 1, '2ph': 2, '3ph': 3}
    if _phase_count.get(inv_type, 0) > _phase_count.get(inst_type, 0):
        raise ValueError(
            f"InverterType '{inv_type}' has more phases than "
            f"InstallationType '{inst_type}'. "
            f"An inverter cannot have more phases than the installation."
        )

    n_inst = _phase_count[inst_type]
    n_inv  = _phase_count[inv_type]

    all_logical     = ['a', 'b', 'c']
    load_phases     = all_logical[:n_inst]
    inverter_phases = all_logical[:n_inv]

    # =============================================================
    # 3. INPUTS -- use last known value if not provided this step
    # =============================================================
    irr_wm2 = list(inputs.get('Irradiance[W/m2]', {}).values()) or [entity.get('irr_wm2', 0.0)]
    irr_wm2 = irr_wm2[0]
    load_mw = list(inputs.get('PowerConsumption[MW]', {}).values()) or [entity.get('last_load_power_mw', 0.0)]
    load_mw = load_mw[0]

    export_cap_mw = list(inputs.get('GridExportLimit[MW]', {}).values()) or [float('inf')]
    export_cap_mw = export_cap_mw[0]
    grid_req_mw = list(inputs.get('GridDemand[MW]', {}).values()) or [0.0]
    grid_req_mw = max(0.0, grid_req_mw[0])

    power_factor = list(inputs.get('PowerFactorDemand', {}).values()) or [1.0]
    power_factor = power_factor[0]
    if power_factor == 0:
        raise ValueError("PowerFactorDemand cannot be zero.")
    q_per_p = math.tan(math.acos(power_factor))

    # =============================================================
    # 4. TIME KEEPING
    # =============================================================
    last_time    = entity.get('last_time', 0)
    step_seconds = max(1, time - last_time)
    step_hours   = step_seconds / 3600.0
    entity['last_time'] = time

    # =============================================================
    # 5. LOAD IMBALANCE -- re-sampled once per hour
    #    The house load is distributed unevenly across installation
    #    phases.  A new set of per-phase weights is drawn every
    #    3600 s of sim time.
    # =============================================================
    last_imbalance_update = entity.get('last_imbalance_update_time', -3600)
    if (time - last_imbalance_update) >= 3600:
        if n_inst == 1:
            imbalance_weights = np.array([1.0])
        else:
            raw = entity_rng.uniform(0.5, 1.5, size=n_inst)
            imbalance_weights = raw / raw.sum()
        entity['load_imbalance_weights'] = imbalance_weights
        entity['last_imbalance_update_time'] = time
    else:
        imbalance_weights = entity['load_imbalance_weights']

    # =============================================================
    # 6. PER-PHASE LOAD DISTRIBUTION
    # =============================================================
    load_per_phase = {}
    for idx, phase in enumerate(load_phases):
        load_per_phase[phase] = load_mw * imbalance_weights[idx]
    for phase in all_logical:
        load_per_phase.setdefault(phase, 0.0)

    # =============================================================
    # 7. PV GENERATION
    # =============================================================
    pv_mw = (irr_wm2 / 1000.0) * peak_mw
    pv_per_phase_mw = pv_mw / n_inv if n_inv > 0 else 0.0

    # =============================================================
    # 8. PER-PHASE SURPLUS (before battery)
    #    Positive -> PV exceeds load on this phase
    #    Negative -> load exceeds PV on this phase
    # =============================================================
    surplus_per_phase = {}
    for phase in all_logical:
        pv_on_phase = pv_per_phase_mw if phase in inverter_phases else 0.0
        surplus_per_phase[phase] = pv_on_phase - load_per_phase[phase]

    # =============================================================
    # 9. SOC UPDATE (integrate last step's battery decision)
    # =============================================================
    soc_mwh = entity.get('SOC[MWh]', 0.0)
    last_charge_power_mw = entity.get('last_charge_power_mw', 0.0)

    eff = (entity['charge_efficiency'] if last_charge_power_mw > 0.0
           else 1.0 / entity['discharge_efficiency'])
    soc_mwh += last_charge_power_mw * step_hours * eff
    soc_mwh = max(0.0, min(cap_mwh, soc_mwh))
    soc_percent = 100.0 * soc_mwh / cap_mwh if cap_mwh > 0 else 0.0

    minimum_battery_operation_time = 10.0  # seconds

    # =============================================================
    # 10. BATTERY & GRID LOGIC
    #
    # The inverter is a single unit with one DC bus (PV + battery).
    # It observes the per-phase surplus but makes the battery
    # decision based on the TOTAL net surplus across all phases.
    #
    # Priority when surplus exists:
    #   1) Satisfy explicit grid demand (GridDemand)
    #   2) Charge battery -- absorb as much surplus as possible
    #   3) Export remaining surplus to grid
    #   4) Curtail if grid export cap exceeded
    #
    # The inverter only injects surplus to the AC bus when the
    # battery cannot absorb it (full capacity or max charge rate
    # exceeded).
    # =============================================================
    surplus_mw      = pv_mw - load_mw   # total net surplus
    pv_curtail_mw   = 0.0
    charge_power_mw = 0.0
    export_to_grid_mw = 0.0

    # ---- CASE A: Net PV surplus -----------------------------------
    if surplus_mw > 0:
        extra_for_grid = 0.0

        # A1) Grid explicitly demands power -- first priority
        if grid_req_mw > 0:
            deliverable    = min(surplus_mw, grid_req_mw)
            extra_for_grid = deliverable
            surplus_mw    -= deliverable
            grid_req_mw   -= deliverable

        # A1b) Still unmet grid demand -> discharge battery
        if grid_req_mw > 0:
            potential_dch = min(grid_req_mw, max_dch_mw)
            min_soc = (potential_dch
                       * (minimum_battery_operation_time / 3600.0)
                       / entity['discharge_efficiency'])
            if soc_mwh > min_soc:
                charge_power_mw = -potential_dch
                grid_req_mw    += charge_power_mw   # negative

        # A2) Remaining surplus -> charge battery first
        #     Only surplus that the battery CANNOT absorb (full
        #     capacity or max charge rate) is injected to AC bus.
        if surplus_mw > 0 and soc_mwh < cap_mwh:
            potential_chg = min(surplus_mw, max_chg_mw)
            if (potential_chg > 0
                    and potential_chg * (minimum_battery_operation_time / 3600.0)
                        <= surplus_mw * step_hours):
                charge_power_mw = potential_chg
                surplus_mw     -= potential_chg

        # A3) Whatever surplus the battery could not absorb -> grid
        extra_for_grid   += surplus_mw
        export_to_grid_mw = min(extra_for_grid, export_cap_mw)
        pv_curtail_mw     = max(extra_for_grid - export_cap_mw, 0.0)

    # ---- CASE B: Net PV deficit -----------------------------------
    else:
        deficit_mw    = -surplus_mw
        potential_dch = min(deficit_mw, max_dch_mw)
        min_soc = (potential_dch
                   * (minimum_battery_operation_time / 3600.0)
                   / entity['discharge_efficiency'])
        if soc_mwh > min_soc:
            charge_power_mw = -potential_dch
            deficit_mw     += charge_power_mw   # negative

        export_to_grid_mw = -deficit_mw   # negative -> grid import

    # =============================================================
    # 10b. EXTERNAL BATTERY SETPOINT (RL agent)
    #   When a setpoint is given it replaces the rule-based battery decision
    #   above.  Positive = charge, negative = discharge (MW).  The setpoint is
    #   clipped to the power limits and to what the SOC can take during the
    #   coming step, so energy is never created or lost.  Whatever the battery
    #   does not cover is exchanged with the grid (import or export).
    # =============================================================
    if battery_setpoint_mw is not None:
        sp = min(max(float(battery_setpoint_mw), -max_dch_mw), max_chg_mw)
        if sp > 0:
            room_mw = (cap_mwh - soc_mwh) / (step_hours_next * entity['charge_efficiency'])
            sp = min(sp, max(room_mw, 0.0))
        elif sp < 0:
            avail_mw = soc_mwh * entity['discharge_efficiency'] / step_hours_next
            sp = max(sp, -max(avail_mw, 0.0))
        charge_power_mw = sp
        pv_curtail_mw = 0.0
        export_to_grid_mw = pv_mw - load_mw - charge_power_mw
        if export_to_grid_mw > export_cap_mw:
            # Export limit active: first stop discharging, then curtail PV.
            excess = export_to_grid_mw - export_cap_mw
            if charge_power_mw < 0:
                less_dch = min(excess, -charge_power_mw)
                charge_power_mw += less_dch
                excess -= less_dch
            pv_curtail_mw = min(excess, pv_mw)
            export_to_grid_mw = pv_mw - load_mw - charge_power_mw - pv_curtail_mw

    # =============================================================
    # 11. NEXT INTERNAL EVENT (battery full / empty)
    # =============================================================
    next_max_adv = time_step

    if charge_power_mw > 0 and soc_mwh < cap_mwh:
        secs_to_full = (3600.0 * (cap_mwh - soc_mwh)
                        / (charge_power_mw * entity['charge_efficiency']))
        next_max_adv = int(min(next_max_adv, secs_to_full))
    elif charge_power_mw < 0 and soc_mwh > 0:
        secs_to_empty = (3600.0 * soc_mwh
                         / (-charge_power_mw / entity['discharge_efficiency']))
        next_max_adv = int(min(next_max_adv, secs_to_empty))

    next_max_adv = max(1, next_max_adv)

    # =============================================================
    # 12. PER-PHASE GRID EXCHANGE
    #
    # Inverter AC output per phase (equal split -- the inverter does
    # NOT compensate for load unbalance):
    #   inverter_ac_phase = (PV_total - battery_charge) / n_inv
    #
    # Net grid power per phase (positive -> import, negative -> export):
    #   grid_phase = load_phase - inverter_ac_phase
    #
    # The per-phase breaker caps how much the house can DRAW from
    # the grid on each phase.
    #
    # Cross-check: sum(net_phase)
    #   = load_mw - inverter_net_mw
    #   = load_mw - (pv_mw - charge_power_mw)
    #   = -export_to_grid_mw  (same total energy balance)
    # =============================================================
    inverter_net_mw       = pv_mw - charge_power_mw - pv_curtail_mw
    inverter_per_phase_mw = inverter_net_mw / n_inv if n_inv > 0 else 0.0

    step_results = {}
    total_breaker_overload = 0.0

    for phase in all_logical:
        load_p = load_per_phase[phase]
        inv_p  = inverter_per_phase_mw if phase in inverter_phases else 0.0

        # Net power at the grid connection (positive = import)
        net_p = load_p - inv_p

        # ---- Per-phase breaker limit (import side only) ----
        breaker_overload = 0.0
        if net_p > breaker_mw:
            breaker_overload        = net_p - breaker_mw
            net_p                   = breaker_mw
            total_breaker_overload += breaker_overload

        step_results[f'P_{phase}_load[MW]']          = net_p
        step_results[f'Q_{phase}_load[MVar]']        = net_p * q_per_p
        step_results[f'Surplus_{phase}[MW]']         = surplus_per_phase[phase]
        step_results[f'BreakerOverload_{phase}[MW]'] = breaker_overload

    step_results['BreakerOverload[MW]'] = total_breaker_overload

    # =============================================================
    # 13. ENERGY ACCOUNTING
    # =============================================================
    grid_exported_mwh = last_results.get('EnergyExported[MWh]', 0.0)
    grid_imported_mwh = last_results.get('EnergyImported[MWh]', 0.0)
    battery_energy_storage_mwh     = last_results.get('BatteryEnergyStored[MWh]', 0.0)
    battery_energy_consumption_mwh = last_results.get('BatteryEnergyConsumed[MWh]', 0.0)

    for phase in all_logical:
        p_phase = step_results[f'P_{phase}_load[MW]']
        if p_phase < 0:
            grid_exported_mwh += (-p_phase) * step_hours
        else:
            grid_imported_mwh += p_phase * step_hours

    curtailment_energy_mwh = (
        last_results.get('CurtailmentEnergy[MWh]', 0.0)
        + entity.get('last_curtailment_power_mw', 0.0) * step_hours
    )
    pv_generation_mwh = (
        last_results.get('PVEnergyGeneration[MWh]', 0.0)
        + entity.get('last_pv_generation_power_mw', 0.0) * step_hours
    )
    energy_consumption_mwh = (
        last_results.get('EnergyConsumption[MWh]', 0.0)
        + entity.get('last_load_power_mw', 0.0) * step_hours
    )

    if entity.get('last_charge_power_mw', 0.0) > 0:
        battery_energy_storage_mwh = (
            last_results.get('BatteryEnergyStored[MWh]', 0.0)
            + entity.get('last_charge_power_mw', 0.0) * step_hours
        )
    elif last_charge_power_mw < 0:
        battery_energy_consumption_mwh = (
            last_results.get('BatteryEnergyConsumed[MWh]', 0.0)
            + (-entity.get('last_charge_power_mw', 0.0)) * step_hours
        )

    # =============================================================
    # 14. STORE STATE FOR NEXT STEP
    # =============================================================
    entity.update({                
        'irr_wm2': irr_wm2,                
        'last_charge_power_mw': charge_power_mw,
        'last_curtailment_power_mw': pv_curtail_mw,
        'last_pv_generation_power_mw': pv_mw,
        'last_load_power_mw': load_mw,
        'SOC[MWh]': soc_mwh,
    })

    step_results.update({                
        'SOC[MWh]':                  soc_mwh,
        'SOC[percent]':              soc_percent,
        'Curtailment[MW]':           pv_curtail_mw,                
        'EnergyExported[MWh]':       grid_exported_mwh,
        'EnergyImported[MWh]':       grid_imported_mwh, 
        'CurtailmentEnergy[MWh]':    curtailment_energy_mwh,
        'PVEnergyGeneration[MWh]':   pv_generation_mwh,
        'EnergyConsumption[MWh]':    energy_consumption_mwh,
        'BatteryEnergyStored[MWh]':  battery_energy_storage_mwh,
        'BatteryEnergyConsumed[MWh]': battery_energy_consumption_mwh,
        'PVPowerGeneration[MW]':     pv_mw,
        'BatteryPower[MW]':          charge_power_mw,
    })

    return step_results, next_max_adv, load_mw
