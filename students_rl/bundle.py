"""Load a scenario bundle (the folder written by ``students_rl.scenario_build``)."""
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandapower as pp


@dataclass
class Bundle:
    path: str
    meta: dict
    houses: pd.DataFrame          # one row per house (static data)
    timestamps: pd.DatetimeIndex  # step grid, Brasilia clock time
    load_kw: dict                 # house_id -> np.ndarray
    irradiance_wm2: dict          # house_id -> np.ndarray
    tariff: pd.DataFrame          # timestamp, posto, import/export price

    @property
    def student_house_id(self) -> str:
        return self.meta["student_house_id"]

    @property
    def step_s(self) -> int:
        return int(self.meta["step_s"])

    @property
    def steps_per_day(self) -> int:
        return 86400 // self.step_s

    def load_net(self):
        """A fresh copy of the pandapower network (safe to modify)."""
        return pp.from_json(os.path.join(self.path, "net.json"))


def load_bundle(path: str) -> Bundle:
    with open(os.path.join(path, "scenario.json")) as f:
        meta = json.load(f)
    houses = pd.read_parquet(os.path.join(path, "houses.parquet"))
    load_kw, irr = {}, {}
    timestamps = None
    for hid in houses.house_id:
        df = pd.read_parquet(os.path.join(path, "houses", f"{hid}.parquet"))
        if timestamps is None:
            timestamps = pd.DatetimeIndex(df.timestamp)
        load_kw[hid] = df.load_kw.to_numpy(dtype=float)
        irr[hid] = df.irradiance_wm2.to_numpy(dtype=float)
    tariff = pd.read_parquet(os.path.join(path, "tariff.parquet"))
    assert np.array_equal(tariff.timestamp.to_numpy(), timestamps.to_numpy())
    return Bundle(path, meta, houses, timestamps, load_kw, irr, tariff)
