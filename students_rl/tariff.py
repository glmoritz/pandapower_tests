"""
Copel "Tarifa Branca" (time-of-use) for residential customers.

Weekdays:
    ponta          18:00 - 20:59   R$ 1.373 / kWh
    intermediario  16:00 - 17:59 and 21:00 - 21:59   R$ 0.913 / kWh
    fora de ponta  all other hours   R$ 0.634 / kWh
Saturdays, Sundays and national holidays: fora de ponta all day.
(For comparison, the conventional flat tariff is R$ 0.768 / kWh.)

EXPORT_PRICE_FACTOR is a placeholder: under Lei 14.300 exported energy is
credited at less than the import price (the TUSD "Fio B" share is not
compensated).  Set it to the value you want the students to use.
"""
import numpy as np
import pandas as pd

PRICE_BRL_KWH = {"fora_ponta": 0.634, "intermediario": 0.913, "ponta": 1.373}
CONVENTIONAL_BRL_KWH = 0.768
EXPORT_PRICE_FACTOR = 0.7      # placeholder, see module docstring

# National holidays inside the default scenario window (2018-01-01 .. 2018-02-28).
HOLIDAYS = {pd.Timestamp("2018-01-01").date()}


def posto(ts: pd.Timestamp) -> str:
    if ts.weekday() >= 5 or ts.date() in HOLIDAYS:
        return "fora_ponta"
    h = ts.hour
    if 18 <= h <= 20:
        return "ponta"
    if h in (16, 17, 21):
        return "intermediario"
    return "fora_ponta"


def build(index_local: pd.DatetimeIndex) -> pd.DataFrame:
    postos = [posto(t) for t in index_local]
    imp = np.array([PRICE_BRL_KWH[p] for p in postos])
    return pd.DataFrame({
        "timestamp": index_local,
        "posto": postos,
        "import_price_brl_kwh": imp,
        "export_price_brl_kwh": imp * EXPORT_PRICE_FACTOR,
    })
