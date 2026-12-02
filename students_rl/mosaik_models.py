"""
Mosaik simulators used by the students' scenario (no Postgres):

- ParquetHouseInputs: replays each house's load and irradiance from the bundle
  (replaces PostgresReaderModel + SolarIrradiationModel).
- CopelController: Copel's curtailment rule (same rule as students_rl.street).
- ParquetWriter: collects any connected output and writes one long-format
  parquet file (replaces PostgresWriterModel).
"""
import os

import mosaik_api_v3 as mosaik_api
import numpy as np
import pandas as pd

from students_rl.bundle import load_bundle
from students_rl.street import DEFAULT_UTILITY, tripped_houses

NO_LIMIT_MW = 1e9   # "no export limit"


# ---------------------------------------------------------------------------
class ParquetHouseInputs(mosaik_api.Simulator):
    META = {
        "api_version": "3.0", "type": "time-based",
        "models": {"HouseInputs": {"public": True, "params": ["house_id"],
                                   "attrs": ["Power[kW]", "Irradiance[W/m2]"]}},
    }

    def __init__(self):
        super().__init__(self.META)
        self.entities = {}

    def init(self, sid, time_resolution, bundle_path, start_step=0, time_step=900):
        self.bundle = load_bundle(bundle_path)
        self.start_step = int(start_step)
        self.time_step = int(time_step)
        return self.meta

    def create(self, num, model, house_id):
        ids = house_id if isinstance(house_id, list) else [house_id]
        out = []
        for h in ids:
            eid = f"Inputs_{h}"
            self.entities[eid] = h
            out.append({"eid": eid, "type": model})
        return out

    def step(self, time, inputs, max_advance):
        self.k = self.start_step + time // self.time_step
        return time + self.time_step

    def get_data(self, outputs):
        data = {}
        for eid, attrs in outputs.items():
            h = self.entities[eid]
            vals = {"Power[kW]": self.bundle.load_kw[h][self.k],
                    "Irradiance[W/m2]": self.bundle.irradiance_wm2[h][self.k]}
            data[eid] = {a: float(vals[a]) for a in attrs}
        return data


# ---------------------------------------------------------------------------
class CopelController(mosaik_api.Simulator):
    """Copel's rule, same as ``students_rl.street``: if a bus went above
    v_trip_pu in the previous step, the export limit is ``curtail_export_kw``
    for the next ``hold_steps`` steps, for every house of the street
    (scope "street") or only for that house (scope "house").  All Copel
    entities must live in this one simulator instance."""
    META = {
        "api_version": "3.0", "type": "time-based",
        "models": {"Copel": {"public": True, "params": ["house_id"],
                             "attrs": ["Vm_a[pu]", "Vm_b[pu]", "Vm_c[pu]",
                                       "GridExportLimit[MW]", "Curtailed"]}},
    }

    def __init__(self):
        super().__init__(self.META)
        self.ent = {}

    def init(self, sid, time_resolution, time_step=900, utility=None):
        self.time_step = int(time_step)
        self.u = dict(DEFAULT_UTILITY)
        self.u.update(utility or {})
        return self.meta

    def create(self, num, model, house_id):
        ids = house_id if isinstance(house_id, list) else [house_id]
        out = []
        for h in ids:
            eid = f"Copel_{h}"
            self.ent[eid] = {"until": -1, "curtailed": False}
            out.append({"eid": eid, "type": model})
        return out

    def step(self, time, inputs, max_advance):
        k = time // self.time_step
        # these voltages are from step k-1 (time-shifted connection)
        v = {eid: [float(np.max(list(inputs.get(eid, {}).get(a, {0: 1.0}).values())))
                   for a in ("Vm_a[pu]", "Vm_b[pu]", "Vm_c[pu]")] for eid in self.ent}
        if k > 0:
            for eid in tripped_houses(v, self.u):
                self.ent[eid]["until"] = (k - 1) + 1 + self.u["hold_steps"]
        for e in self.ent.values():
            e["curtailed"] = k < e["until"]
        return time + self.time_step

    def get_data(self, outputs):
        data = {}
        for eid, attrs in outputs.items():
            e = self.ent[eid]
            lim = self.u["curtail_export_kw"] / 1000.0 if e["curtailed"] else NO_LIMIT_MW
            vals = {"GridExportLimit[MW]": lim, "Curtailed": int(e["curtailed"])}
            data[eid] = {a: vals[a] for a in attrs if a in vals}
        return data


# ---------------------------------------------------------------------------
class ParquetWriter(mosaik_api.Simulator):
    """Stores every input it receives as rows (time_s, entity, attr, value)."""
    META = {
        "api_version": "3.0", "type": "event-based",
        "models": {"Writer": {"public": True, "any_inputs": True, "params": [], "attrs": []}},
    }

    def __init__(self):
        super().__init__(self.META)
        self.rows = []

    def init(self, sid, time_resolution, out_file, start_timestamp=None, step_s=900):
        self.out_file = out_file
        self.start = pd.Timestamp(start_timestamp) if start_timestamp else None
        return self.meta

    def create(self, num, model):
        return [{"eid": "Writer", "type": model}]

    def step(self, time, inputs, max_advance):
        for attrs in inputs.values():
            for attr, by_src in attrs.items():
                for src, val in by_src.items():
                    sim, _, eid = src.partition(".")
                    self.rows.append((time, eid, attr, float(val)))
        return None

    def finalize(self):
        df = pd.DataFrame(self.rows, columns=["time_s", "entity", "attr", "value"])
        if self.start is not None:
            df.insert(0, "timestamp", self.start + pd.to_timedelta(df.time_s, unit="s"))
        os.makedirs(os.path.dirname(os.path.abspath(self.out_file)), exist_ok=True)
        df.to_parquet(self.out_file, index=False)
