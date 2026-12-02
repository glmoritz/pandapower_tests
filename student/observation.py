"""
OPTIONAL: what your agent sees.  Return a 1-D numpy array.

``o`` holds what the house knows before acting:
  o["v_prev_pu"]  voltage measured in the previous step {"a", "b", "c"}
  o["curtailed_by_copel"], o["soc_frac"], o["pv_kw"], o["pv_kwp"], o["load_kw"],
  o["battery_kwh_capacity"], o["hour"], o["is_weekend_or_holiday"], o["posto"],
  o["import_price_brl_kwh"], o["export_price_brl_kwh"], o["position"], o["n_houses"]
The street signal Copel broadcasts every 15 minutes:
  o["street_v_max_prev_pu"]   highest voltage of the street in the previous step
  o["street_frac_curtailed"]  fraction of the houses curtailed now (0..1)
  o["street_mean_soc_frac"]   how full the street's batteries are on average (0..1)

Keep the numbers roughly between -1 and 1: neural networks learn better.
"""
from students_rl.env import default_observation


def observation(o):
    return default_observation(o)
