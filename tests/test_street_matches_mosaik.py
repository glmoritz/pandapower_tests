"""The Gymnasium street (students_rl.street) must reproduce the mosaik scenario."""
import os
import sys
import warnings

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
warnings.filterwarnings("ignore")

from students_rl.bundle import load_bundle  # noqa: E402
from students_rl.mosaik_scenario import pivot, run_scenario  # noqa: E402
from students_rl.street import Street  # noqa: E402

BUNDLE = os.path.join(ROOT, "scenarios", "street_12")


@pytest.mark.parametrize("scope", ["street", "house"])
def test_street_matches_mosaik(tmp_path, scope):
    start_day, days = 10, 2
    utility = {"scope": scope}
    res = run_scenario(BUNDLE, str(tmp_path / "m.parquet"), start_day=start_day, days=days, record_lines=False,
                       utility=utility)
    b = load_bundle(BUNDLE)
    s = Street(b, utility=utility)
    s.reset(start_day * b.steps_per_day)
    n = days * b.steps_per_day
    v_street = {h: [] for h in s.ids}
    soc_street = {h: [] for h in s.ids}
    cur_street = {h: [] for h in s.ids}
    for _ in range(n):
        infos, ok = s.step({})
        assert ok
        for h, i in infos.items():
            v_street[h].append([i["v_pu"]["a"], i["v_pu"]["b"], i["v_pu"]["c"]])
            soc_street[h].append(i["soc_frac"] * 100)
            cur_street[h].append(i["curtailed_by_copel"])

    va, vb, vc = (pivot(res, f"Vm_{p}[pu]") for p in "abc")
    soc = pivot(res, "SOC[percent]")
    cur = pivot(res, "Curtailed")
    assert len(va) == n
    assert sum(sum(c) for c in cur_street.values()) > 0, "scenario should trigger curtailment"
    for r in b.houses.itertuples():
        bus = f"Bus-{r.bus}"
        vm = np.column_stack([va[bus], vb[bus], vc[bus]])
        np.testing.assert_allclose(np.array(v_street[r.house_id]), vm, atol=1e-9, err_msg=r.house_id)
        np.testing.assert_allclose(soc_street[r.house_id], soc[f"HouseholdProducer_{r.house_id}"], atol=1e-9)
        np.testing.assert_array_equal(cur_street[r.house_id], cur[f"Copel_{r.house_id}"].astype(bool))
    flags = np.array([cur_street[h] for h in s.ids])
    if scope == "street":      # the whole transformer is curtailed together
        assert (flags == flags[0]).all()
    else:                      # houses near the transformer are spared
        assert not (flags == flags[0]).all()
