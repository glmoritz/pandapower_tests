"""
The students' street in mosaik: every house follows the duilio policy, Copel
curtails houses whose bus is over-voltage, results go to a parquet file.

No learning happens here.  This is the scenario to explore: change PV sizes,
batteries, the transformer voltage or Copel's rule and look at the network.

    from students_rl.mosaik_scenario import run_scenario
    results = run_scenario("scenarios/street_12", "results/baseline.parquet",
                           start_day=10, days=3)
"""
import os
import shutil
import sys
import tempfile

import mosaik
import pandas as pd
import pandapower as pp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from students_rl.bundle import load_bundle  # noqa: E402

SIM_CONFIG = {
    "Pandapower": {"python": "students_rl.pandapower_adapter:Simulator"},
    "HouseholdProducer": {"python": "household_producer.HouseholdProducerModel:HouseholdProducerModel"},
    "Inputs": {"python": "students_rl.mosaik_models:ParquetHouseInputs"},
    "Copel": {"python": "students_rl.mosaik_models:CopelController"},
    "Writer": {"python": "students_rl.mosaik_models:ParquetWriter"},
}
PHASES = ("a", "b", "c")


def _allow_nested_event_loop():
    """mosaik uses asyncio.run(); inside Jupyter an event loop is already running."""
    import asyncio
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    import nest_asyncio
    nest_asyncio.apply()


def apply_overrides(bundle_path, house_overrides=None, ext_grid_vm_pu=None):
    """Copy the bundle to a temp folder with some parameters changed.

    house_overrides: {house_id: {"pv_kwp": 8.0, "battery_kwh": 10.0, ...}}
    """
    if not house_overrides and ext_grid_vm_pu is None:
        return bundle_path
    tmp = tempfile.mkdtemp(prefix="bundle_")
    dst = os.path.join(tmp, os.path.basename(os.path.normpath(bundle_path)))
    shutil.copytree(bundle_path, dst)
    if house_overrides:
        h = pd.read_parquet(os.path.join(dst, "houses.parquet")).set_index("house_id")
        for hid, changes in house_overrides.items():
            for col, val in changes.items():
                h.loc[hid, col] = val
            if "battery_kwh" in changes:   # keep Powerwall power/energy ratios
                h.loc[hid, "max_charge_kw"] = 8.0 / 13.5 * changes["battery_kwh"]
                h.loc[hid, "max_discharge_kw"] = 11.5 / 13.5 * changes["battery_kwh"]
        h.reset_index().to_parquet(os.path.join(dst, "houses.parquet"), index=False)
    if ext_grid_vm_pu is not None:
        net = pp.from_json(os.path.join(dst, "net.json"))
        net.ext_grid["vm_pu"] = ext_grid_vm_pu
        pp.to_json(net, os.path.join(dst, "net.json"))
    return dst


def run_scenario(bundle_path, out_file, start_day=0, days=1, utility=None,
                 house_overrides=None, ext_grid_vm_pu=None, record_lines=True):
    """Run the street with every house on the duilio policy.

    Returns the results as a long-format DataFrame
    (timestamp, time_s, entity, attr, value) and writes it to ``out_file``.
    """
    _allow_nested_event_loop()
    bundle_path = apply_overrides(bundle_path, house_overrides, ext_grid_vm_pu)
    b = load_bundle(bundle_path)
    step = b.step_s
    k0 = start_day * b.steps_per_day
    until = int(days * 86400)
    u = dict(b.meta.get("utility", {}))
    u.update(utility or {})

    world = mosaik.World(SIM_CONFIG, debug=False)
    net = b.load_net()
    pp_sim = world.start("Pandapower", step_size=step, asymmetric_flow=True)
    grid = pp_sim.Grid(net=net)
    buses = {e.extra_info["index"]: e for e in grid.children if e.type == "Bus"}
    lines = [e for e in grid.children if e.type == "Line"]
    trafos = [e for e in grid.children if e.type == "Transformer"]

    houses_sim = world.start("HouseholdProducer", sim_start=str(b.timestamps[k0]), time_step=step,
                             date_format="%Y-%m-%d %H:%M:%S", type="hybrid", event_substeps=False)
    inputs_sim = world.start("Inputs", bundle_path=bundle_path, start_step=k0, time_step=step)
    copel_sim = world.start("Copel", time_step=step, utility=u)
    writer = world.start("Writer", out_file=out_file, start_timestamp=str(b.timestamps[k0])).Writer()

    for r in b.houses.itertuples():
        house = houses_sim.HouseholdProducer(
            SolarPeakPower_MW=r.pv_kwp / 1000.0, StorageCapacity_MWh=r.battery_kwh / 1000.0,
            InitialSOC_percent=r.initial_soc_percent, MaxChargePower_MW=r.max_charge_kw / 1000.0,
            MaxDischargePower_MW=r.max_discharge_kw / 1000.0, InverterType=r.inverter_type,
            InstallationType=r.installation_type, BreakerLimit_MW=r.breaker_per_phase_kw / 1000.0,
            Index=r.house_id)
        inp = inputs_sim.HouseInputs(house_id=r.house_id)
        copel = copel_sim.Copel(house_id=r.house_id)
        bus = buses[int(r.bus)]

        world.connect(inp, house, ("Power[kW]", "PowerConsumption[MW]"), transform=lambda kw: kw / 1000.0)
        world.connect(inp, house, ("Irradiance[W/m2]", "Irradiance[W/m2]"))
        world.connect(copel, house, "GridExportLimit[MW]")
        for k, phys in enumerate(r.installation_phases.split(",")):
            lp = PHASES[k]
            world.connect(house, bus, (f"P_{lp}_load[MW]", f"P_{phys}_load[MW]"),
                          (f"Q_{lp}_load[MVar]", f"Q_{phys}_load[MVar]"))
        world.connect(bus, copel, "Vm_a[pu]", "Vm_b[pu]", "Vm_c[pu]", time_shifted=True,
                      initial_data={"Vm_a[pu]": 1.0, "Vm_b[pu]": 1.0, "Vm_c[pu]": 1.0})

        world.connect(house, writer, "SOC[percent]", "PVPowerGeneration[MW]", "BatteryPower[MW]",
                      "Curtailment[MW]", "P_a_load[MW]", "P_b_load[MW]", "P_c_load[MW]")
        world.connect(inp, writer, "Power[kW]", "Irradiance[W/m2]")
        world.connect(copel, writer, "Curtailed")

    for bus in buses.values():
        world.connect(bus, writer, "Vm_a[pu]", "Vm_b[pu]", "Vm_c[pu]")
    if record_lines:
        for line in lines:
            world.connect(line, writer, "Loading[%]", "I_n_from[kA]")
        for t in trafos:
            world.connect(t, writer, "Loading[%]")

    world.run(until=until, print_progress=False)
    return pd.read_parquet(out_file)


def pivot(results, attr):
    """One column per entity for one attribute, indexed by timestamp."""
    df = results[results.attr == attr]
    return df.pivot_table(index="timestamp", columns="entity", values="value")


def summary_by_house(results, bundle):
    """Curtailed energy and hours above 1.05 pu for each house in a mosaik run."""
    dt_h = bundle.step_s / 3600.0
    cur = pivot(results, "Curtailment[MW]") * 1000.0 * dt_h
    vmax = pd.concat([pivot(results, f"Vm_{p}[pu]") for p in "abc"]).groupby(level=0).max()
    rows = []
    for r in bundle.houses.sort_values("position").itertuples():
        rows.append(dict(house=r.house_id, position=r.position, pv_kwp=round(r.pv_kwp, 1),
                         battery_kwh=r.battery_kwh, policy=r.policy,
                         curtailed_kwh=cur[f"HouseholdProducer_{r.house_id}"].sum(),
                         hours_over_105=float((vmax[f"Bus-{r.bus}"] > 1.05).sum()) * dt_h,
                         v_max_pu=float(vmax[f"Bus-{r.bus}"].max())))
    return pd.DataFrame(rows).set_index("house")
