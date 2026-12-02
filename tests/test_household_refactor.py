"""The refactored HouseholdProducerModel must reproduce the pre-refactor model exactly."""
import importlib.util
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REF_COMMIT = "d89dbf0"  # last commit before the household_core refactor


def _load_old_model():
    code = subprocess.check_output(
        ["git", "show", f"{REF_COMMIT}:household_producer/HouseholdProducerModel.py"], cwd=ROOT, text=True)
    path = os.path.join(tempfile.mkdtemp(), "old_household_model.py")
    with open(path, "w") as f:
        f.write(code)
    spec = importlib.util.spec_from_file_location("old_household_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HouseholdProducerModel


def _make(cls):
    sim = cls()
    sim.init("H", time_resolution=1, time_step=900, sim_start="2018-01-01 00:00:00",
             date_format="%Y-%m-%d %H:%M:%S")
    sim.enable_balance_breakpoint = False
    houses = dict(
        SolarPeakPower_MW=[0.010, 0.004, 0.006, 0.0],
        StorageCapacity_MWh=[0.0135, 0.0, 0.005, 0.002],
        InitialSOC_percent=[50.0, 0.0, 100.0, 10.0],
        MaxChargePower_MW=[0.008, 0.0, 0.003, 0.001],
        MaxDischargePower_MW=[0.0115, 0.0, 0.004, 0.0015],
        InverterType=["3ph", "1ph", "1ph", "1ph"],
        InstallationType=["3ph", "1ph", "2ph", "1ph"],
        BreakerLimit_MW=[0.010, 0.004, 0.003, 0.005],
        Index=["bus1", "bus2", "bus3", "bus4"],
    )
    sim.create(4, "HouseholdProducer", **houses)
    return sim


def test_refactor_is_bit_identical():
    old, new = _make(_load_old_model()), _make(__import__(
        "household_producer.HouseholdProducerModel", fromlist=["x"]).HouseholdProducerModel)
    rng = np.random.default_rng(0)
    t = 0
    for k in range(3000):
        inputs = {}
        for eid in old.entities:
            d = {}
            if rng.random() < 0.9:
                d["Irradiance[W/m2]"] = {"irr": float(max(0, rng.normal(500, 400)))}
            if rng.random() < 0.9:
                d["PowerConsumption[MW]"] = {"load": float(rng.uniform(0, 0.008))}
            if rng.random() < 0.1:
                d["GridExportLimit[MW]"] = {"op": float(rng.uniform(0, 0.005))}
            if rng.random() < 0.1:
                d["GridDemand[MW]"] = {"op": float(rng.uniform(0, 0.005))}
            inputs[eid] = d
        t_old = old.step(t, inputs, 10**9)
        t_new = new.step(t, inputs, 10**9)
        assert t_old == t_new
        assert old.results == new.results, f"mismatch at step {k}"
        t = t_old
