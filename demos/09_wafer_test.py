"""Probe wafers die by die, then compare the yield with theory."""
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Rectangle
from style import AXIS, BLUE, INK, MUTED, ORANGE, figure, picture, save_gif
from fabsim import wafer_test as wt

N, D0, SIZE, WAFERS = 45, 0.1, 18.0, 400
rng = np.random.default_rng(7)
centres, good, defects = wt.simulate_wafer(SIZE, SIZE, D0, rng=rng)
order = np.lexsort((centres[:, 0], -centres[:, 1]))           # prober path, row by row
sides = np.linspace(4, 30, 60)
sample_sides = np.array([6, 10, 14, 18, 22, 26, 30.0])
sampled = [np.mean([wt.simulate_wafer(s, s, D0, rng=rng)[1].mean() for _ in range(WAFERS)])
           for s in sample_sides]
fig, (ax, ax2) = figure("9. Wafer test and yield", size=(8.4, 4.2))
area = (sides / 10) ** 2
ax2.plot(area, wt.negative_binomial_yield(area, D0), color=BLUE, label="clustered (neg. binomial)")
ax2.plot(area, wt.poisson_yield(area, D0), color=ORANGE, label="random (Poisson)")
ax2.plot((sample_sides / 10) ** 2, sampled, "o", color=BLUE, ms=8, mec="white", mew=2,
         label=f"simulated, {WAFERS} wafers each")
ax2.set(xlim=(0, 9.3), ylim=(0.3, 1.02), xlabel="die area [cm²]", ylabel="yield",
        title=f"Bigger dies yield worse (D₀ = {D0} / cm²)")
ax2.legend(loc="lower left")


def update(i):
    done = order[: int(np.ceil(len(order) * (i + 1) / N))]
    ax.clear()
    picture(ax, f"Probed {len(done)}/{len(order)} dies, {good[done].mean():.0%} good")
    ax.add_patch(Circle((0, 0), 150, fc="#f9f9f9", ec=AXIS, lw=1.5))
    tested = np.isin(np.arange(len(centres)), done)
    colors = np.where(~tested, "#e7e7e7", np.where(good, "#84b9f3", "#dc3c3d"))
    boxes = [Rectangle(c - SIZE / 2 + 0.6, SIZE - 1.2, SIZE - 1.2) for c in centres]
    ax.add_collection(PatchCollection(boxes, facecolors=colors, edgecolors="none"))
    for c in centres[tested & ~good]:
        ax.text(*c, "×", ha="center", va="center", color="white", fontweight="bold")
    ax.plot(defects[:, 0], defects[:, 1], ".", color=INK, ms=2.5)
    ax.text(0, -166, "blue = good, red × = fail, dot = defect", ha="center", color=MUTED)
    ax.set(xlim=(-153, 153), ylim=(-172, 153))
    ax.set_aspect("equal")


fig.subplots_adjust(top=0.84, bottom=0.12, left=0.02, right=0.97, wspace=0.18)
save_gif(fig, update, N, "09_wafer_test")
