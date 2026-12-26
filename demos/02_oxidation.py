"""Grow oxide in dry O2 and in steam at 1000 °C."""
import numpy as np
from style import BLUE, ORANGE, OXIDE, SILICON, figure, picture, save_gif
from fabsim import oxidation

N, T_END, TEMP = 50, 4.0, 1000
t = np.linspace(0, T_END, 400)
curves = {a: 1e3 * oxidation.oxide_thickness(t, TEMP, a) for a in ("dry", "wet")}
fig, (ax, ax2) = figure(f"2. Thermal oxidation at {TEMP} °C (Deal-Grove)")


def update(i):
    now = T_END * (i + 1) / N
    ax.clear()
    picture(ax, "Oxide grows into and out of the wafer")
    for x0, ambient in ((0, "dry"), (1.15, "wet")):
        x = np.interp(now, t, curves[ambient])
        bottom, top = -oxidation.SI_CONSUMED * x, (1 - oxidation.SI_CONSUMED) * x
        ax.fill_between([x0, x0 + 1], -600, bottom, color=SILICON, lw=0)
        ax.fill_between([x0, x0 + 1], bottom, top, color=OXIDE, lw=0)
        ax.text(x0 + 0.5, top + 25, f"{ambient}: {x:.0f} nm SiO₂", ha="center")
        ax.text(x0 + 0.5, -500, "Si", ha="center", color="white", fontweight="bold")
    ax.axhline(0, color="#191919", lw=1, ls="--")
    ax.text(1.075, -14, "original\nsurface", ha="center", va="top", fontsize=6.5)
    ax.set(ylim=(-600, 620), xlim=(-0.02, 2.17))
    ax2.clear()
    m = t <= now
    for ambient, color, name in (("dry", BLUE, "dry O₂"), ("wet", ORANGE, "wet (H₂O)")):
        ax2.plot(t[m], curves[ambient][m], color=color, label=name)
    ax2.set(xlim=(0, T_END), ylim=(0, 1000), xlabel="time [h]", ylabel="oxide thickness [nm]",
            title="Thickness on (100) silicon")
    ax2.legend(loc="upper left")


fig.subplots_adjust(top=0.82, bottom=0.14, left=0.03, right=0.97, wspace=0.2)
save_gif(fig, update, N, "02_oxidation")
