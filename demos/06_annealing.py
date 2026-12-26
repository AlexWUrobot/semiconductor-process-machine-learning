"""Same implant, two anneals: a slow furnace against a fast spike."""
import numpy as np
from style import BLUE, INK, MUTED, ORANGE, figure, save_gif
from fabsim import diffusion as diff

N, BACKGROUND = 45, 1e17
z = np.arange(0, 500, 1.0)
start = 1e20 * np.exp(-((z - 40) / 18) ** 2 / 2)
RECIPES = {"Furnace: 950 °C, 30 min": (950, 1800, BLUE, "min", 60),
           "Spike: 1050 °C, 2 s": (1050, 2.0, ORANGE, "s", 1)}
runs = {}
for name, (temp, seconds, *_) in RECIPES.items():
    c = [start]
    for _ in range(N):
        c.append(diff.anneal(c[-1], 1.0, seconds / N, temp, "B", steps=20))
    runs[name] = c
fig, axes = figure("6. Annealing: activate the boron, keep the junction shallow", sharey=True)


def update(i):
    for ax, (name, (_, seconds, color, unit, scale)) in zip(axes, RECIPES.items()):
        c = runs[name][i]
        ax.clear()
        ax.semilogy(z, np.maximum(start, 1), color=MUTED, lw=1.2, ls="--", label="as implanted")
        ax.semilogy(z, np.maximum(c, 1), color=color, label="annealed")
        ax.axhline(BACKGROUND, color=INK, lw=0.8)
        ax.text(495, BACKGROUND * 1.2, "n-type background", ha="right", fontsize=7.5)
        xj = diff.junction_depth(z, c, BACKGROUND)
        ax.plot(xj, BACKGROUND, "o", color=color, ms=8, mec="white", mew=2)
        ax.set(xlim=(0, 500), ylim=(1e16, 3e20), xlabel="depth [nm]", title=name)
        ax.text(0.97, 0.66, f"t = {i / N * seconds / scale:.1f} {unit}\njunction {xj:.0f} nm",
                transform=ax.transAxes, ha="right", va="top")
        ax.legend(loc="upper right")
    axes[0].set_ylabel("boron [cm⁻³]")


fig.subplots_adjust(top=0.82, bottom=0.14, left=0.08, right=0.98, wspace=0.08)
save_gif(fig, update, N + 1, "06_annealing")
