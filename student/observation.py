"""
OPTIONAL: what your agent sees.  Return a 1-D numpy array.

``o`` holds what the house knows before acting:
  o["v_prev_pu"]  voltage measured in the previous step {"a", "b", "c"}
  o["curtailed_by_copel"], o["soc_frac"], o["pv_kw"], o["pv_kwp"], o["load_kw"],
  o["battery_kwh_capacity"], o["hour"], o["is_weekend_or_holiday"], o["posto"],
  o["import_price_brl_kwh"], o["export_price_brl_kwh"], o["position"], o["n_houses"]

Keep the numbers roughly between -1 and 1: neural networks learn better.
"""
from students_rl.env import default_observation


def observation(o):
    return default_observation(o)
