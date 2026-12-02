"""
Build the students' scenario and export it as a parquet bundle.

Run by the instructor (needs read-only access to the duilio Postgres):

    python -m students_rl.scenario_build --out scenarios/street_12

The scenario is a single residential street: one MV/LV transformer feeding a
chain of houses on an overhead line.  Every house has PV and follows the
duilio (rule-based) policy, except the last house on the street, which is the
student's.  The end of a long feeder is where voltage rise is worst and where
one house has the most influence on its own voltage.

Nothing here writes to the database.
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import pandapower as pp
from sqlalchemy import text

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from irradiation_model.SolarIrradiationModel import SolarIrradiationModel  # noqa: E402
from students_rl.db import engine  # noqa: E402
from students_rl import tariff  # noqa: E402

# Bundle timestamps are Brasilia clock time (fixed UTC-3, no daylight saving).
LOCAL_UTC_OFFSET_H = -3

DEFAULTS = dict(
    name="street_12",
    description="Single residential street, 12 houses with PV; the student's house is the last one.",
    seed=2026,
    start_local="2018-01-01 00:00:00",
    days=59,                      # Jan + Feb 2018 (southern-hemisphere summer)
    step_s=900,
    latitude=-25.4505,            # Curitiba
    longitude=-49.2310,
    n_houses=12,
    spacing_m=40.0,               # distance between consecutive houses
    line_std_type="OH1",
    trafo_sn_mva=0.075,           # typical 75 kVA pole-mounted transformer
    ext_grid_vm_pu=1.00,
    house_avg_load_kw=(0.3, 0.8), # January average, chosen to resemble Brazilian homes
    neighbour_pv_kwp=(3.5, 5.6),
    neighbour_battery_kwh=[5.0],  # cycled over neighbours; every house has a battery (needed for stage 2)
    student_pv_kwp=12.0,
    student_battery_kwh=13.5,     # Tesla Powerwall 3
    breaker_per_phase_kw=9.2,     # 40 A @ 230 V
    initial_soc_percent=50.0,
    train_days=45,                # first 45 days for training, rest held out
    # Copel curtailment rule (see students_rl/street.py)
    utility=dict(v_trip_pu=1.05, curtail_export_kw=0.0, hold_steps=4, scope="street"),
)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
def build_net(cfg):
    """Chain feeder: MV bus -> trafo -> LV bus 0 -> house 1 -> ... -> house N."""
    net = pp.create_empty_network(name=cfg["name"])
    pp.create_std_type(net, {"c_nf_per_km": 0.0, "r_ohm_per_km": 0.4917,
                             "x_ohm_per_km": 0.2847, "max_i_ka": 1.0, "type": "ol"},
                       name="OH1", element="line")
    mv = pp.create_bus(net, vn_kv=20.0, name="MV Bus")
    pp.create_ext_grid(net, mv, vm_pu=cfg["ext_grid_vm_pu"], va_degree=0.0,
                       s_sc_max_mva=100.0, s_sc_min_mva=100.0, rx_max=1.0, rx_min=1.0)
    lv = pp.create_bus(net, vn_kv=0.4, name="Trafo LV")
    pp.create_transformer_from_parameters(
        net, mv, lv, sn_mva=cfg["trafo_sn_mva"], vn_hv_kv=20.0, vn_lv_kv=0.4,
        vkr_percent=1.0, vk_percent=4.123106, pfe_kw=0.0, i0_percent=0.0,
        shift_degree=30, tap_pos=0.0, name="Street trafo")

    house_buses = []
    prev = lv
    for i in range(cfg["n_houses"]):
        b = pp.create_bus(net, vn_kv=0.4, name=f"House {i + 1:02d}")
        pp.create_line(net, prev, b, length_km=cfg["spacing_m"] / 1000.0,
                       std_type=cfg["line_std_type"], name=f"Line {prev}-{b}")
        house_buses.append(b)
        prev = b

    # Zero-sequence data, same convention as duilio_3ph_evaluate.py
    net.ext_grid["r0x0_max"] = 5.0
    net.ext_grid["x0x_max"] = 5.0
    net.line["r0_ohm_per_km"] = net.line["r_ohm_per_km"] * 3
    net.line["x0_ohm_per_km"] = net.line["x_ohm_per_km"] * 3
    net.line["c0_nf_per_km"] = net.line["c_nf_per_km"] * 3
    net.trafo["vector_group"] = "Dyn"
    net.trafo["vk0_percent"] = net.trafo["vk_percent"]
    net.trafo["mag0_percent"] = 100
    net.trafo["mag0_rx"] = 0
    net.trafo["si0_hv_partial"] = 0.9
    net.trafo["vkr0_percent"] = net.trafo["vkr_percent"]
    return net, house_buses


# ---------------------------------------------------------------------------
# Houses
# ---------------------------------------------------------------------------
def pick_buildings(cfg, n):
    """Deterministically pick n buildings whose January average load is in range."""
    lo, hi = cfg["house_avg_load_kw"]
    sql = text("""
        SELECT bldg_id, AVG(electricity_total_energy_consumption) / 24.0 AS avg_kw
        FROM building_power.daily_energy
        WHERE day >= '2018-01-01' AND day < '2018-02-01'
        GROUP BY bldg_id
        HAVING AVG(electricity_total_energy_consumption) / 24.0 BETWEEN :lo AND :hi
        ORDER BY md5(bldg_id::text || :salt)
        LIMIT :n
    """)
    with engine().connect() as c:
        rows = c.execute(sql, {"lo": lo, "hi": hi, "salt": str(cfg["seed"]), "n": n}).fetchall()
    if len(rows) < n:
        raise RuntimeError(f"only {len(rows)} buildings match {lo}-{hi} kW")
    return [(int(r[0]), float(r[1])) for r in rows]


def build_houses(cfg, house_buses):
    rng = np.random.default_rng(cfg["seed"])
    n = len(house_buses)
    buildings = pick_buildings(cfg, n)
    rows = []
    for i, bus in enumerate(house_buses):
        is_student = i == n - 1
        bldg_id, avg_kw = buildings[i]
        if is_student:
            pv_kwp = cfg["student_pv_kwp"]
            bat_kwh = cfg["student_battery_kwh"]
            inst, inv, phases = "3ph", "3ph", ["a", "b", "c"]
        else:
            pv_kwp = float(rng.uniform(*cfg["neighbour_pv_kwp"]))
            bat_kwh = float(cfg["neighbour_battery_kwh"][i % len(cfg["neighbour_battery_kwh"])])
            inst, inv = "1ph", "1ph"
            phases = [["a", "b", "c"][i % 3]]          # spread neighbours over the phases
        rows.append(dict(
            house_id=f"bus{bus}",
            bus=int(bus),
            position=i + 1,
            policy="student" if is_student else "duilio",
            bldg_id=bldg_id,
            avg_load_kw_jan=avg_kw,
            pv_kwp=pv_kwp,
            battery_kwh=bat_kwh,
            max_charge_kw=(8.0 / 13.5) * bat_kwh,      # Powerwall 3 ratios, as in generate_power_profile.py
            max_discharge_kw=(11.5 / 13.5) * bat_kwh,
            initial_soc_percent=cfg["initial_soc_percent"],
            installation_type=inst,
            inverter_type=inv,
            installation_phases=",".join(phases),     # logical phase k -> physical phase phases[k]
            breaker_per_phase_kw=cfg["breaker_per_phase_kw"],
        ))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Time series
# ---------------------------------------------------------------------------
def local_index(cfg):
    start = pd.Timestamp(cfg["start_local"])
    return pd.date_range(start, periods=int(cfg["days"] * 86400 / cfg["step_s"]),
                         freq=f"{cfg['step_s']}s")


def fetch_load_kw(bldg_id, idx_local):
    """Building load on the step grid, same as-of rule as PostgresReaderModel."""
    to_utc = pd.Timedelta(hours=-LOCAL_UTC_OFFSET_H)
    t0, t1 = idx_local[0] + to_utc, idx_local[-1] + to_utc
    sql = text("""
        SELECT sample_time AS t, electricity_total_energy_consumption / 0.25 AS kw
        FROM building_power.building_power
        WHERE bldg_id = :b AND sample_time >= :t0 AND sample_time <= :t1
          AND electricity_total_energy_consumption IS NOT NULL
        ORDER BY sample_time
    """)
    with engine().connect() as c:
        df = pd.read_sql(sql, c, params={"b": bldg_id, "t0": t0.strftime("%Y-%m-%d %H:%M:%S+00"),
                                          "t1": t1.strftime("%Y-%m-%d %H:%M:%S+00")})
    s = pd.Series(df["kw"].to_numpy(), index=pd.to_datetime(df["t"], utc=True).dt.tz_localize(None))
    vals = s.asof(idx_local + to_utc).to_numpy()
    return np.nan_to_num(vals, nan=0.0)


def irradiance_wm2(cfg, idx_local):
    """One irradiance series for the whole street (houses are a few hundred metres apart)."""
    sim = SolarIrradiationModel()
    start_utc = idx_local[0] - pd.Timedelta(hours=LOCAL_UTC_OFFSET_H)
    sim.init("Irr", time_resolution=1, time_step=cfg["step_s"],
             sim_start=start_utc.strftime("%Y-%m-%d %H:%M:%S"), date_format="%Y-%m-%d %H:%M:%S",
             master_seed_sequence=np.random.SeedSequence(cfg["seed"]))
    sim.create(1, "SolarIrradiation", latitude=cfg["latitude"], longitude=cfg["longitude"], Index="street")
    out = np.empty(len(idx_local))
    for k in range(len(idx_local)):
        sim.step(k * cfg["step_s"], {}, None)
        out[k] = float(sim.results["SolarIrradiation_street"]["DNI[W/m2]"])
    return out


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------
def export(cfg, out_dir):
    os.makedirs(os.path.join(out_dir, "houses"), exist_ok=True)
    net, house_buses = build_net(cfg)
    houses = build_houses(cfg, house_buses)
    idx = local_index(cfg)

    pp.to_json(net, os.path.join(out_dir, "net.json"))
    houses.to_parquet(os.path.join(out_dir, "houses.parquet"), index=False)

    irr = irradiance_wm2(cfg, idx)
    for _, h in houses.iterrows():
        load = fetch_load_kw(int(h.bldg_id), idx)
        pd.DataFrame({"timestamp": idx, "load_kw": load, "irradiance_wm2": irr}).to_parquet(
            os.path.join(out_dir, "houses", f"{h.house_id}.parquet"), index=False)
        print(f"  {h.house_id}: bldg {h.bldg_id}, mean load {load.mean():.2f} kW, PV {h.pv_kwp:.1f} kWp")

    tariff.build(idx).to_parquet(os.path.join(out_dir, "tariff.parquet"), index=False)

    meta = dict(cfg)
    meta.update(
        student_house_id=houses.loc[houses.policy == "student", "house_id"].item(),
        timezone="America/Sao_Paulo standard time (UTC-3, no DST)",
        end_local=str(idx[-1]),
        n_steps=len(idx),
        voltage_limits_pu=dict(  # ANEEL PRODIST Modulo 8, nominal 220/127 V class, relative to nominal
            adequate=[0.92, 1.05], precarious_high=[1.05, 1.06], critical_above=1.06),
        units=dict(load_kw="kW", irradiance_wm2="W/m2", prices="BRL/kWh"),
    )
    with open(os.path.join(out_dir, "scenario.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Bundle written to {out_dir}")
    return out_dir


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="JSON file overriding DEFAULTS")
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        with open(args.config) as f:
            cfg.update(json.load(f))
    export(cfg, args.out)


if __name__ == "__main__":
    main()
