"""
YOUR REWARD FUNCTION.

The environment calls ``reward(info)`` once per 15-minute step, after the
power flow.  ``info`` is a dict; the most useful keys are:

  Voltage at your bus (per unit, 1.0 = nominal)
    info["v_pu"]            {"a": .., "b": .., "c": ..}  this step, after your action
    info["v_max_pu"]        highest of the three phases
    info["v_limits_pu"]     PRODIST limits: adequate up to 1.05, precarious up to 1.06
  Copel (the utility)
    info["curtailed_by_copel"]   True if Copel blocked your export this step
                                 (Copel blocks the whole street for 1 h when any
                                 house goes above 1.05 pu)
    info["curtailed_kwh"]        PV energy you lost because of that
    info["lost_revenue_brl"]     money you lost because of that
    info["copel_fine_brl"]       fine for the energy you exported during an
                                 interval with overvoltage (R$ 1/kWh)
  Your house
    info["pv_kw"], info["load_kw"], info["battery_kw"] (+ charging), info["soc_frac"] (0..1)
    info["grid_kw"] (+ import, - export), info["import_kwh"], info["export_kwh"]
  Money (Copel Tarifa Branca)
    info["posto"]  "fora_ponta" | "intermediario" | "ponta"
    info["import_price_brl_kwh"], info["export_price_brl_kwh"]
    info["energy_cost_brl"]   what this step cost you (negative = you earned)
  The street
    info["street_v_max_pu"], info["trafo_loading_percent"], info["n_houses_curtailed"],
    info["street_over_limit"]  True if any house of the street went above 1.05 pu this step
  Stage 2 only
    info["street"]   the info dict of every house, {house_id: info}

Return a float: higher is better.
"""


def reward(info):
    # Starting point: pay less, lose less to Copel.  Improve it!
    return -(info["energy_cost_brl"] + info["lost_revenue_brl"] + info["copel_fine_brl"])
