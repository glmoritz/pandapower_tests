"""Plots used by the notebooks."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from students_rl.mosaik_scenario import pivot

V_LIMIT = 1.05


def plot_street(bundle, ax=None):
    """The street as a line: transformer on the left, houses along the feeder."""
    h = bundle.houses.sort_values("position")
    ax = ax or plt.subplots(figsize=(12, 3))[1]
    x = h.position.to_numpy()
    ax.plot([0, x.max()], [0, 0], color="0.4", lw=2, zorder=1)
    ax.scatter([0], [0], marker="s", s=200, color="0.2", zorder=2)
    ax.annotate("trafo\n75 kVA", (0, 0), (0, -0.55), ha="center", fontsize=8)
    colors = ["tab:red" if p == "student" else "tab:blue" for p in h.policy]
    ax.scatter(x, np.zeros_like(x), s=40 + 25 * h.pv_kwp, color=colors, zorder=3)
    for r in h.itertuples():
        ax.annotate(f"{r.house_id}\n{r.pv_kwp:.1f} kWp\n{r.battery_kwh:.0f} kWh\nfase {r.installation_phases}",
                    (r.position, 0), (r.position, 0.25), ha="center", fontsize=7)
    ax.set_ylim(-0.8, 1.0)
    ax.set_yticks([])
    ax.set_xlabel(f"posição na rua (vão de {bundle.meta['spacing_m']:.0f} m)")
    ax.set_title("A rua: vermelho = casa do aluno, azul = vizinhos (política duilio)")
    return ax


def plot_bus_voltages(results, bundle, ax=None):
    """Highest phase voltage of every house bus over time."""
    ax = ax or plt.subplots(figsize=(12, 4))[1]
    vmax = pd.concat([pivot(results, f"Vm_{p}[pu]") for p in "abc"]).groupby(level=0).max()
    cmap = plt.get_cmap("viridis")
    n = len(bundle.houses)
    for r in bundle.houses.sort_values("position").itertuples():
        col = f"Bus-{r.bus}"
        lw = 2.0 if r.policy == "student" else 0.8
        ax.plot(vmax.index, vmax[col], color="tab:red" if r.policy == "student" else cmap(r.position / n),
                lw=lw, label=r.house_id if r.policy == "student" else None)
    ax.axhline(V_LIMIT, color="k", ls="--", lw=1, label="limite 1,05 pu")
    ax.set_ylabel("tensão máxima entre fases [pu]")
    ax.legend(loc="upper left")
    ax.set_title("Tensão em cada casa (cores: início → fim da rua)")
    return ax


def plot_house(results, house_id, ax=None):
    """PV, load, battery and curtailment of one house from a mosaik run."""
    ax = ax or plt.subplots(figsize=(12, 4))[1]
    eid = f"HouseholdProducer_{house_id}"
    pv = pivot(results, "PVPowerGeneration[MW]")[eid] * 1000
    bat = pivot(results, "BatteryPower[MW]")[eid] * 1000
    cur = pivot(results, "Curtailment[MW]")[eid] * 1000
    load = pivot(results, "Power[kW]")[f"Inputs_{house_id}"]
    soc = pivot(results, "SOC[percent]")[eid]
    ax.plot(pv.index, pv, color="gold", label="PV [kW]")
    ax.plot(load.index, load, color="tab:gray", label="consumo [kW]")
    ax.plot(bat.index, bat, color="tab:green", label="bateria [kW] (+ carrega)")
    ax.fill_between(cur.index, 0, cur, color="tab:red", alpha=0.4, label="cortado pela Copel [kW]")
    ax2 = ax.twinx()
    ax2.plot(soc.index, soc, color="tab:green", ls=":", label="SOC [%]")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("SOC [%]")
    ax.set_ylabel("potência [kW]")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title(f"Casa {house_id}")
    return ax


def plot_episode(steps, title="", axes=None):
    """One or more days from evaluate_stage1(..., keep_steps=True)."""
    if axes is None:
        _, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    t = pd.to_datetime(steps.timestamp)
    axes[0].plot(t, steps.pv_kw, color="gold", label="PV")
    axes[0].plot(t, steps.load_kw, color="tab:gray", label="consumo")
    axes[0].plot(t, steps.battery_kw, color="tab:green", label="bateria (+ carrega)")
    axes[0].fill_between(t, 0, steps.curtailed_kwh / steps.dt_h, color="tab:red", alpha=0.4, label="cortado")
    axes[0].set_ylabel("kW")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[1].plot(t, steps.v_max_pu, color="tab:purple")
    axes[1].axhline(V_LIMIT, color="k", ls="--", lw=1)
    axes[1].set_ylabel("tensão máx [pu]")
    axes[2].plot(t, steps.soc_frac * 100, color="tab:green", label="SOC [%]")
    ax3 = axes[2].twinx()
    ax3.step(t, steps.import_price_brl_kwh, color="tab:orange", where="post", label="preço compra")
    ax3.set_ylabel("R$/kWh")
    axes[2].set_ylabel("SOC [%]")
    axes[0].set_title(title)
    return axes
