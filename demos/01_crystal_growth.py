"""Pull a silicon ingot and watch the dopant pile up toward its tail."""
import numpy as np
from style import AQUA, BLUE, BLUES, MUTED, ORANGE, figure, picture, save_gif
from fabsim import crystal

C0, N = 1e15, 50
fig, (ax, ax2) = figure("1. Czochralski crystal growth")
runs = {s: crystal.pull_ingot(C0, k) for s, k in crystal.SEGREGATION.items()}
g, solid, _ = runs["P"]
X, Y = np.meshgrid(np.linspace(-1, 1, 160), np.linspace(0, 1, 240))   # Y: 0 = seed end


def update(i):
    frac = 0.9 * (i + 1) / N
    ax.clear()
    picture(ax, "Phosphorus in the ingot (darker = more)")
    length = 2.2 * frac / 0.9
    radius = 0.5 * np.clip(Y * length / 0.3, 0.08, 1) ** 0.7
    c = np.interp(Y * frac, g, solid)
    img = np.ma.masked_where(np.abs(X) > radius, np.log10(c))
    ax.imshow(img, extent=(-1, 1, 0.55, 0.55 + length), cmap=BLUES, vmin=14.3, vmax=15.4,
              aspect="auto")
    level = 0.55 * (1 - 0.75 * frac)
    ax.fill_between([-0.9, 0.9], level - 0.1, 0.55, color="#ffffff")
    ax.fill_between([-0.85, 0.85], 0, 0.55, color=ORANGE, alpha=0.35 + 0.4 * (1 - level))
    ax.plot([-0.88, -0.88, 0.88, 0.88], [0.75, -0.03, -0.03, 0.75], color=MUTED, lw=4)
    ax.text(0, 0.25, "molten silicon, 1414 °C", ha="center", va="center")
    ax.annotate("seed end", (0, 0.55 + length), (0, 6), textcoords="offset points", ha="center")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-0.1, 3.1)
    ax2.clear()
    for (s, (gg, cs, _)), color in zip(runs.items(), (BLUE, ORANGE, AQUA)):
        m = gg <= frac
        ax2.semilogy(gg[m], cs[m] / C0, color=color, label=f"{s}  (k = {crystal.SEGREGATION[s]})")
    ax2.set(xlim=(0, 0.92), ylim=(0.2, 3), xlabel="fraction of melt solidified",
            ylabel="concentration / initial melt", title="Dopant along the ingot")
    ax2.set_yticks([0.2, 0.5, 1, 2, 3])
    ax2.set_yticklabels(["0.2", "0.5", "1", "2", "3"])
    ax2.minorticks_off()
    ax2.legend(loc="upper left")


fig.subplots_adjust(top=0.82, bottom=0.14, left=0.03, right=0.97, wspace=0.2)
save_gif(fig, update, N, "01_crystal_growth")
