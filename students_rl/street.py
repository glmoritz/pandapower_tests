"""
Street: the physics shared by the single-house and the shared-policy environments.

One call to ``Street.step`` advances the whole street by one step (15 min):

1. Copel's rule sets each house's export limit from what Copel saw in the
   previous step.  With ``scope="street"`` (default): if any bus of the
   transformer went above ``v_trip_pu``, no house of the street may export for
   the next ``hold_steps`` steps.  With ``scope="house"``: only the house whose
   bus went above the limit.  PV can still feed the house and the battery;
   only the energy that would have gone to the grid is lost.
   Copel also fines ``fine_brl_per_kwh`` on every kWh exported during an
   interval in which the limit was exceeded (by every exporting house of the
   street, or with scope "house" only by the house that exceeded it).  Copel
   only knows what the meters measure: exported energy and voltage.
2. Every house runs ``household_core.household_step``.  Houses listed in
   ``setpoints`` use the given battery setpoint (a learning agent); all other
   houses use the duilio rule-based policy.
3. Per-phase P/Q of every house go into the pandapower network and a
   three-phase power flow is solved.
4. Copel reads each house's bus voltage, which decides the next export limits.
"""
import copy

import numpy as np
import pandapower as pp

from household_producer.household_core import household_step, make_entity
from students_rl.tariff import HOLIDAYS

PHASES = ("a", "b", "c")

DEFAULT_UTILITY = dict(
    v_trip_pu=1.05,          # PRODIST adequate upper limit
    curtail_export_kw=0.0,   # export allowed while curtailed
    hold_steps=4,            # how long the curtailment lasts (4 x 15 min = 1 h)
    scope="street",          # "street": everyone under the transformer pays; "house": only who tripped
    fine_brl_per_kwh=1.0,    # fine on energy exported during an interval with overvoltage
)


def tripped_houses(v_by_house, utility):
    """Houses whose export Copel blocks after seeing these bus voltages."""
    over = [h for h, v in v_by_house.items() if max(v) > utility["v_trip_pu"]]
    if utility.get("scope", "street") == "street" and over:
        return list(v_by_house)
    if utility.get("scope", "street") not in ("street", "house"):
        raise ValueError(f"utility scope must be 'street' or 'house', not {utility['scope']!r}")
    return over


def entity_for(row, initial_soc_percent=None):
    soc = row.initial_soc_percent if initial_soc_percent is None else initial_soc_percent
    return make_entity(
        f"HouseholdProducer_{row.house_id}",
        SolarPeakPower_MW=row.pv_kwp / 1000.0,
        StorageCapacity_MWh=row.battery_kwh / 1000.0,
        InitialSOC_percent=soc,
        MaxChargePower_MW=row.max_charge_kw / 1000.0,
        MaxDischargePower_MW=row.max_discharge_kw / 1000.0,
        BreakerLimit_MW=row.breaker_per_phase_kw / 1000.0,
        InverterType=row.inverter_type,
        InstallationType=row.installation_type,
    )


class Street:
    def __init__(self, bundle, utility=None):
        self.b = bundle
        self.utility = dict(DEFAULT_UTILITY)
        self.utility.update(bundle.meta.get("utility", {}))
        self.utility.update(utility or {})
        self.step_s = bundle.step_s
        self.dt_h = self.step_s / 3600.0
        self.n_steps_total = len(bundle.timestamps)

        self.houses = bundle.houses.reset_index(drop=True)
        self.ids = list(self.houses.house_id)
        self.row = {r.house_id: r for r in self.houses.itertuples()}
        self.buses = np.array([int(b) for b in self.houses.bus])
        # logical house phase -> physical phase index, per house
        self.pmap = {r.house_id: {PHASES[k]: PHASES.index(p) for k, p in enumerate(r.installation_phases.split(","))}
                     for r in self.houses.itertuples()}

        self.net = bundle.load_net()
        self.al_idx = np.array([pp.create_asymmetric_load(self.net, int(b), 0.0, 0.0, 0.0, name=h)
                                for h, b in zip(self.ids, self.buses)])
        self.load_kw = np.stack([bundle.load_kw[h] for h in self.ids])          # (houses, steps)
        self.irr = np.stack([bundle.irradiance_wm2[h] for h in self.ids])
        tariff = bundle.tariff
        self.posto = tariff.posto.to_numpy()
        self.p_imp = tariff.import_price_brl_kwh.to_numpy(dtype=float)
        self.p_exp = tariff.export_price_brl_kwh.to_numpy(dtype=float)

    # ------------------------------------------------------------------ state
    def reset(self, k0, soc_percent=None):
        """Start at step k0. soc_percent: {house_id: percent} overrides for some houses."""
        soc_percent = soc_percent or {}
        self.k = k0
        self.ent = {h: entity_for(self.row[h], soc_percent.get(h)) for h in self.ids}
        for e in self.ent.values():
            e["last_time"] = k0 * self.step_s
        self.last = {h: {} for h in self.ids}
        self.curtail_until = {h: -1 for h in self.ids}
        # Voltage seen "before" the start: previous step with every battery idle.
        kp = max(k0 - 1, 0)
        ent_bak, last_bak = copy.deepcopy(self.ent), dict(self.last)
        res = {h: self._house_step(h, kp, 0.0, np.inf) for h in self.ids}
        self.ent, self.last = ent_bak, last_bak
        self._solve(res)
        self.v = self._bus_voltages()
        return self.v

    def _house_step(self, h, k, setpoint_mw, export_cap_mw):
        i = self.ids.index(h)
        inputs = {"Irradiance[W/m2]": {"x": float(self.irr[i, k])},
                  "PowerConsumption[MW]": {"x": float(self.load_kw[i, k]) / 1000.0},
                  "GridExportLimit[MW]": {"copel": float(export_cap_mw)}}
        res, _, load_mw = household_step(self.ent[h], k * self.step_s, inputs, self.last[h], self.step_s,
                                         battery_setpoint_mw=setpoint_mw)
        self.last[h] = res
        res = dict(res)
        res["_load_mw"] = load_mw
        return res

    def _solve(self, res):
        P = np.zeros((len(self.ids), 3))
        Q = np.zeros((len(self.ids), 3))
        for i, h in enumerate(self.ids):
            for lp, j in self.pmap[h].items():
                P[i, j] += res[h][f"P_{lp}_load[MW]"]
                Q[i, j] += res[h][f"Q_{lp}_load[MVar]"]
        al = self.net.asymmetric_load
        al.loc[self.al_idx, ["p_a_mw", "p_b_mw", "p_c_mw"]] = P
        al.loc[self.al_idx, ["q_a_mvar", "q_b_mvar", "q_c_mvar"]] = Q
        self._grid_kw = 1000.0 * P
        try:
            pp.runpp_3ph(self.net)
            return True
        except Exception:
            return False

    def _bus_voltages(self):
        r = self.net.res_bus_3ph.loc[self.buses, ["vm_a_pu", "vm_b_pu", "vm_c_pu"]].to_numpy()
        return {h: r[i] for i, h in enumerate(self.ids)}

    # ------------------------------------------------------------------- step
    def step(self, setpoints):
        """Advance one step.

        Args:
            setpoints: {house_id: battery setpoint in MW (+ charge)} for learning
                houses.  Houses not listed follow the duilio policy.
        Returns:
            (infos, converged): infos is {house_id: info dict}, see ``house_info``.
        """
        k = self.k
        curtailed = {h: k < self.curtail_until[h] for h in self.ids}
        cap = {h: (self.utility["curtail_export_kw"] / 1000.0 if curtailed[h] else np.inf) for h in self.ids}
        v_prev = self.v
        res = {h: self._house_step(h, k, setpoints.get(h), cap[h]) for h in self.ids}
        converged = self._solve(res)
        fined = set()
        if converged:
            self.v = self._bus_voltages()
            fined = set(tripped_houses(self.v, self.utility))
            for h in fined:
                self.curtail_until[h] = k + 1 + self.utility["hold_steps"]
        street = {
            "street_v_max_pu": float(max(v.max() for v in self.v.values())) if converged else np.nan,
            "trafo_loading_percent": float(self.net.res_trafo_3ph.loading_percent.iloc[0]) if converged else np.nan,
            "n_houses_curtailed": int(sum(curtailed.values())),
            "street_over_limit": bool(converged and max(v.max() for v in self.v.values()) > self.utility["v_trip_pu"]),
        }
        infos = {h: self.house_info(h, k, res[h], v_prev[h], curtailed[h], street, converged, h in fined)
                 for h in self.ids}
        self.last_infos = infos
        self.k += 1
        return infos, converged

    def house_info(self, h, k, res, v_prev, curtailed, street, converged, fined=False):
        """Everything a reward function may use, for one house and one step."""
        i = self.ids.index(h)
        ts = self.b.timestamps[k]
        g = self._grid_kw[i]
        import_kwh = float(np.clip(g, 0, None).sum()) * self.dt_h
        export_kwh = float(np.clip(-g, 0, None).sum()) * self.dt_h
        curtailed_kwh = 1000.0 * res["Curtailment[MW]"] * self.dt_h
        v = self.v[h] if converged else np.full(3, np.nan)
        row = self.row[h]
        info = {
            # time
            "timestamp": ts, "hour": ts.hour + ts.minute / 60.0, "dt_h": self.dt_h,
            "is_weekend_or_holiday": ts.weekday() >= 5 or ts.date() in HOLIDAYS,
            # voltage at this house's bus
            "v_pu": {"a": float(v[0]), "b": float(v[1]), "c": float(v[2])},
            "v_max_pu": float(np.max(v)),
            "v_prev_pu": {"a": float(v_prev[0]), "b": float(v_prev[1]), "c": float(v_prev[2])},
            "v_limits_pu": self.b.meta["voltage_limits_pu"],
            # Copel
            "curtailed_by_copel": bool(curtailed),
            "curtailed_kwh": curtailed_kwh,
            "lost_revenue_brl": curtailed_kwh * self.p_exp[k],
            "copel_fine_brl": export_kwh * self.utility["fine_brl_per_kwh"] if fined else 0.0,
            # the house
            "house_id": h, "position": int(row.position), "pv_kwp": float(row.pv_kwp),
            "battery_kwh_capacity": float(row.battery_kwh),
            "pv_kw": 1000.0 * res["PVPowerGeneration[MW]"],
            "load_kw": 1000.0 * res["_load_mw"],
            "battery_kw": 1000.0 * res["BatteryPower[MW]"],     # + charging, - discharging
            "soc_kwh": 1000.0 * res["SOC[MWh]"],
            "soc_frac": res["SOC[percent]"] / 100.0,
            "breaker_overload_kw": 1000.0 * res["BreakerOverload[MW]"],
            "grid_kw_per_phase": {p: float(g[j]) for j, p in enumerate(PHASES)},  # + import, - export
            "grid_kw": float(g.sum()),
            "import_kwh": import_kwh, "export_kwh": export_kwh,
            # money
            "posto": self.posto[k], "import_price_brl_kwh": float(self.p_imp[k]),
            "export_price_brl_kwh": float(self.p_exp[k]),
            "energy_cost_brl": import_kwh * self.p_imp[k] - export_kwh * self.p_exp[k],
            "converged": converged,
        }
        info.update(street)
        return info

    def observation_info(self, h):
        """What a house knows when it decides step ``self.k`` (before acting)."""
        k = min(self.k, self.n_steps_total - 1)
        i = self.ids.index(h)
        ts = self.b.timestamps[k]
        row = self.row[h]
        e = self.ent[h]
        cap = e["StorageCapacity_MWh"]
        v = self.v[h]
        caps = [self.ent[x]["StorageCapacity_MWh"] for x in self.ids]
        socs = [self.ent[x]["SOC[MWh]"] for x in self.ids]
        return {
            # the street signal Copel broadcasts (measured in the previous step)
            "street_v_max_prev_pu": float(max(x.max() for x in self.v.values())),
            "street_frac_curtailed": sum(k < u for u in self.curtail_until.values()) / len(self.ids),
            "street_mean_soc_frac": float(sum(socs) / sum(caps)) if sum(caps) > 0 else 0.0,
            "timestamp": ts, "hour": ts.hour + ts.minute / 60.0,
            "is_weekend_or_holiday": ts.weekday() >= 5 or ts.date() in HOLIDAYS,
            "v_prev_pu": {"a": float(v[0]), "b": float(v[1]), "c": float(v[2])},
            "curtailed_by_copel": k < self.curtail_until[h],
            "soc_frac": (e["SOC[MWh]"] / cap) if cap > 0 else 0.0,
            "pv_kw": self.irr[i, k] / 1000.0 * float(row.pv_kwp),
            "pv_kwp": float(row.pv_kwp),
            "battery_kwh_capacity": float(row.battery_kwh),
            "load_kw": float(self.load_kw[i, k]),
            "position": int(row.position), "n_houses": len(self.ids),
            "posto": self.posto[k], "import_price_brl_kwh": float(self.p_imp[k]),
            "export_price_brl_kwh": float(self.p_exp[k]),
        }
