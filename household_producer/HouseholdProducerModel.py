import pandas as pd
import pvlib
import numpy as np
from datetime import datetime, timedelta
import hashlib
import math
import os
from numbers import Number

try:
    from .household_core import household_step
except ImportError:  # loaded as a top-level module
    from household_core import household_step

import mosaik_api_v3 as mosaik_api
from typing_extensions import override

from mosaik_api_v3.types import (
        CreateResult,
        EntityId,
        InputData,
        Meta,
        ModelDescription,
        OutputData,
        OutputRequest,
        Time,
)


DATE_FORMAT = 'YYYY-MM-DD HH:mm:ss'

SENTINEL = object()

META: Meta = {
    "api_version": "3.0",
    "type": "hybrid",
    "models": {
        "HouseholdProducer": {
            "public": True,            
            "params": ['SolarPeakPower_MW', 'StorageCapacity_MWh', 'InitialSOC_percent',
                       'MaxChargePower_MW', 'MaxDischargePower_MW', 'InverterType',
                       'InstallationType', 'BreakerLimit_MW', 'Index'],
            "trigger": ['Irradiance[W/m2]', 'PowerConsumption[MW]', 'GridExportLimit[MW]',
                         'GridDemand[MW]', 'PowerFactorDemand'],
            "persistent": ['P_a_load[MW]',
                           'P_b_load[MW]',
                           'P_c_load[MW]',
                           'Q_a_load[MVar]',
                           'Q_b_load[MVar]',
                           'Q_c_load[MVar]', 
                           'SOC[MWh]',
                           'SOC[percent]', 
                           'Curtailment[MW]',
                           'CurtailmentEnergy[MWh]',
                           'EnergyExported[MWh]', 
                           'EnergyImported[MWh]', 
                           'PVEnergyGeneration[MWh]',
                           'PVPowerGeneration[MW]',
                           'EnergyConsumption[MWh]',
                           'BatteryEnergyStored[MWh]',
                           'BatteryEnergyConsumed[MWh]',
                           'BatteryPower[MW]',
                           'Surplus_a[MW]',
                           'Surplus_b[MW]',
                           'Surplus_c[MW]',
                           'BreakerOverload_a[MW]',
                           'BreakerOverload_b[MW]',
                           'BreakerOverload_c[MW]',
                           'BreakerOverload[MW]',
                           ],

            "non-trigger": [],
            "non-persistent": [],
        }
    },
}      


class HouseholdProducerModel(mosaik_api.Simulator):
    def __init__(self):
        super().__init__(META)
        self.start_date = None
        self.attrs = None
        self.sid = None
        self.eid = None
        self.eid_prefix = 'HouseholdProducer'
        self.eids = []        
        self.type = None
        self.time_res = None 
        self.entities = {}
        self.results = {}
        self.start_date = None
        self.enable_balance_breakpoint = False
        self.balance_tolerance_mw = 1e-6
        
    
    @override    
    def init(self, sid, time_resolution, time_step, sim_start, date_format=None, type="hybrid",
             enable_balance_breakpoint=False, balance_tolerance_mw=1e-6):
        self.type = type
        self.time_step = time_step
        if self.type != "hybrid":
            print("This simulator type is always hybrid")
            self.type = 'hybrid'
        
        self.sid = sid
        self.time_res = pd.Timedelta(time_resolution, unit='seconds')
        self.start_date = pd.to_datetime(sim_start, format=date_format)
        env_flag = os.getenv('HOUSEHOLD_BALANCE_BREAKPOINT', '')
        # Opt-in only: a breakpoint() inside a batch job (e.g. SLURM) hangs it silently.
        self.enable_balance_breakpoint = bool(enable_balance_breakpoint) or env_flag.lower() in ('1', 'true', 'yes', 'on')
        self.balance_tolerance_mw = float(balance_tolerance_mw)
        

        return self.meta

    def _trigger_balance_breakpoint(self, *, entity_key, time_s, values_by_var, balance_mw):
        if not self.enable_balance_breakpoint:
            return

        debug_payload = {
            'entity': entity_key,
            'time_s': time_s,
            'balance_mw': balance_mw,
            'tolerance_mw': self.balance_tolerance_mw,
            'P_a_load[MW]': values_by_var.get('P_a_load[MW]'),
            'P_b_load[MW]': values_by_var.get('P_b_load[MW]'),
            'P_c_load[MW]': values_by_var.get('P_c_load[MW]'),
            'PowerConsumption[MW]': values_by_var.get('PowerConsumption[MW]'),
            'BreakerOverload[MW]': values_by_var.get('BreakerOverload[MW]'),
            'BreakerOverload_a[MW]': values_by_var.get('BreakerOverload_a[MW]'),
            'BreakerOverload_b[MW]': values_by_var.get('BreakerOverload_b[MW]'),
            'BreakerOverload_c[MW]': values_by_var.get('BreakerOverload_c[MW]'),
            'PVPowerGeneration[MW]': values_by_var.get('PVPowerGeneration[MW]'),
            'BatteryPower[MW]': values_by_var.get('BatteryPower[MW]'),
        }
        print(
            "[BALANCE-ERROR] Household identity violation "
            f"entity={entity_key} t={time_s}s "
            f"balance={balance_mw:.12f} MW tol={self.balance_tolerance_mw} MW"
        )
        print(f"[BALANCE-ERROR] payload={debug_payload}")
        breakpoint()

    def _compute_balance_mw(self, values_by_var):
        p_sum = (
            float(values_by_var.get('P_a_load[MW]', 0.0))
            + float(values_by_var.get('P_b_load[MW]', 0.0))
            + float(values_by_var.get('P_c_load[MW]', 0.0))
        )
        overload_total = float(values_by_var.get('BreakerOverload[MW]', 0.0))
        if overload_total == 0.0:
            overload_total = (
                float(values_by_var.get('BreakerOverload_a[MW]', 0.0))
                + float(values_by_var.get('BreakerOverload_b[MW]', 0.0))
                + float(values_by_var.get('BreakerOverload_c[MW]', 0.0))
            )

        pv = float(values_by_var.get('PVPowerGeneration[MW]', 0.0))
        battery = float(values_by_var.get('BatteryPower[MW]', 0.0))
        power_consumption = float(values_by_var.get('PowerConsumption[MW]', 0.0))

        return p_sum + overload_total + pv - battery - power_consumption

    def _check_balance_identity(self, *, entity_key, time_s, values_by_var):
        required = (
            'PVPowerGeneration[MW]',
            'BatteryPower[MW]',
        )
        if not all(var in values_by_var for var in required):
            return

        balance_mw = self._compute_balance_mw(values_by_var)
        if not math.isfinite(balance_mw) or abs(balance_mw) > self.balance_tolerance_mw:
            self._trigger_balance_breakpoint(
                entity_key=entity_key,
                time_s=time_s,
                values_by_var=values_by_var,
                balance_mw=balance_mw,
            )

    @override
    def create(self, num, model, **params):
        if model != self.eid_prefix:
            raise ValueError('Invalid model "%s"' % model)
        
        # Ensure all params are lists of size num or a single item if num = 1
        for key, value in params.items():
            if num == 1 and not isinstance(value, list):
                params[key] = [value]  # Wrap single item in a list
            elif not isinstance(value, list) or len(value) != num:
                raise ValueError(f'Parameter "{key}" must be a list of size {num}')


        entities = []
        for i in range(num):
            eid = f'{self.eid_prefix}_{params.get("Index")[i]}'
            if eid in self.entities:
                raise ValueError(f'Entity ID "{eid}" already exists.')  
            self.entities[eid] = {
                'SOC[MWh]': (params['InitialSOC_percent'][i]/100.0)*params['StorageCapacity_MWh'][i],         
                'SolarPeakPower_MW': params['SolarPeakPower_MW'][i],
                'StorageCapacity_MWh': params['StorageCapacity_MWh'][i],                
                'MaxChargePower_MW': params['MaxChargePower_MW'][i],
                'MaxDischargePower_MW': params['MaxDischargePower_MW'][i],
                'BreakerLimit_MW': params.get('BreakerLimit_MW', [float('inf')])[i],
                'InverterType': params.get('InverterType', ['3ph'])[i],
                'InstallationType': params.get('InstallationType', ['3ph'])[i],
                # sha256, not hash(): Python salts str hashes per process, so hash()
                # gave a different load-imbalance sequence on every run.
                'rng': np.random.default_rng(int.from_bytes(hashlib.sha256(
                    f'{self.eid_prefix}_{params.get("Index")[i]}'.encode()).digest()[:4], 'little')),
                # Per-hour load imbalance state (initialised to equal weights; refreshed every 3600 s)
                'load_imbalance_weights': None,  # will be set at first step
                'last_imbalance_update_time': -3600,  # force resample at t=0
                'last_pv_generation_power_mw': 0.0,
                'last_load_power_mw': 0.0,
                'last_charge_power_mw': 0.0,
                'last_curtailment_power_mw': 0.0,
                'charge_efficiency': 0.95, #tesla powerwall 3
                'discharge_efficiency': 0.90, #tesla powerwall 3
                'time': 0
            }
            entities.append({'eid': eid, 'type': model})
             
        return entities
    
    
    def step(self, time, inputs, max_advance):
        """
        Hybrid step with per-phase power-flow awareness.

        Physical model -- Normal Grid-Tied (Parallel) Inverter:
          - The grid acts as a stiff voltage source on each phase (grid-forming).
          - The inverter operates in grid-following mode as a controlled current
            source, injecting power into the home's AC bus in parallel with the
            grid.
          - The inverter splits its AC output EQUALLY across its phases --
            it does NOT compensate for load unbalance.  If the house draws
            3kW on Phase A, 1kW on Phase B, and 0kW on Phase C, and the
            inverter outputs 3kW total, it injects 1kW per phase.
          - Each installation phase has an independent breaker that limits how
            much power the house can draw from the grid on that phase.
          - The inverter prioritises sending surplus energy to the battery.
            Only surplus that the battery cannot absorb (full or max-charge-rate
            exceeded) is injected to the AC bus and potentially exported.

        Per-phase flow:
          1. Distribute house load across installation phases (hourly
             imbalance weights).
          2. Compute PV output per inverter phase (equal split).
          3. Compute per-phase surplus = PV_per_phase - load_per_phase.
          4. Battery charge / discharge based on total net surplus
             (the inverter is one unit with one DC bus).
          5. Inverter AC output per phase = (PV - battery_charge) / n_inv.
          6. Net grid per phase = load - inverter_output  (pos -> import).
          7. Apply per-phase breaker limit on grid import.
        """
        for eid, entity in self.entities.items():
            step_results, next_max_adv, load_mw = household_step(
                entity, time, inputs.get(eid, {}), self.results.get(eid, {}),
                self.time_step)


            if self.enable_balance_breakpoint:
                values_by_var = dict(step_results)
                values_by_var['PowerConsumption[MW]'] = load_mw
                self._check_balance_identity(
                    entity_key=eid,
                    time_s=time,
                    values_by_var=values_by_var,
                )
            
            # Keep a snapshot for get_data()
            self.results[eid] = {}
            self.results[eid].update(step_results)

        return time + next_max_adv


    def get_data(self, outputs):
        data = {}
        for eid, attrs in outputs.items():
            if eid not in self.results:
                raise ValueError('Unknown entity ID "%s"' % eid)
            data[eid] = {}
            for attr in attrs:
                value = self.results[eid][attr]
                if isinstance(value, np.floating) or isinstance(value, np.integer):
                    data[eid][attr] = value.item()
                elif isinstance(value, Number):
                    data[eid][attr] = value
                else:
                    data[eid][attr] = value

        return data


def main():
    return mosaik_api.start_simulation(HouseholdProducerModel(), 'household-producer-model simulator')


if __name__ == '__main__':
    main()
