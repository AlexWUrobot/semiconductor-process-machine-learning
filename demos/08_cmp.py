"""Polish a die, with and without dummy fill."""
import numpy as np
from style import BLUE, BLUES, ORANGE, figure, picture, save_gif
from fabsim import cmp

N, SECONDS, START = 45, 100.0, 1100.0
layout = cmp.example_die()
cases = {"As designed": layout, "With dummy fill": cmp.add_dummy_fill(layout)}
density = {k: cmp.effective_density(v, 5) for k, v in cases.items()}
times = np.linspace(0, SECONDS, N + 1)
thick = {k: [START - cmp.polish(d, max(t, 1e-6))[0] for t in times] for k, d in density.items()}
spread = {k: [h.max() - h.min() for h in v] for k, v in thick.items()}
fig, axes = figure("8. Chemical-mechanical polishing", ncols=3, size=(9.4, 3.7))
bar = None


def update(i):
    global bar
    for ax, (name, maps) in zip(axes, thick.items()):
        ax.clear()
        picture(ax, name)
        im = ax.imshow(maps[i], cmap=BLUES, vmin=0, vmax=START)
    if bar is None:
        bar = fig.colorbar(im, ax=list(axes[:2]), shrink=0.8, pad=0.02)
        bar.set_label("oxide left [nm]")
        bar.outline.set_visible(False)
    ax = axes[2]
    ax.clear()
    for (name, s), color in zip(spread.items(), (BLUE, ORANGE)):
        ax.plot(times[: i + 1], s[: i + 1], color=color, label=name)
    ax.set(xlim=(0, SECONDS), ylim=(0, 520), xlabel="polish time [s]",
           title="Thickness range across die [nm]")
    ax.legend(loc="lower right")


fig.subplots_adjust(top=0.8, bottom=0.15, left=0.02, right=0.98, wspace=0.12)
save_gif(fig, update, N + 1, "08_cmp")
