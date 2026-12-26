"""Fire boron, phosphorus and arsenic into silicon at the same energy."""
import numpy as np
from style import AQUA, BLUE, MUTED, ORANGE, figure, save_gif
from fabsim import implant

N, IONS, ENERGY, DOSE = 40, 1500, 60, 1e14
COLORS = {"B": BLUE, "P": ORANGE, "As": AQUA}
runs = {s: implant.implant(s, ENERGY, IONS, n_tracks=N) for s in COLORS}
fig, (ax, ax2) = figure(f"5. Ion implantation at {ENERGY} keV (Monte Carlo)")
ax.set(xlim=(-190, 190), ylim=(340, -25), xlabel="lateral position [nm]", ylabel="depth [nm]",
       title="Ion tracks (dots = where they stop)")
ax.axhline(0, color=MUTED, lw=1.5)
edges = np.arange(0, 345, 10.0)
centres = 0.5 * (edges[1:] + edges[:-1])


def update(i):
    for s, color in COLORS.items():
        r = runs[s]
        track = r["tracks"][:, i]
        ax.plot(track[:, 0], track[:, 1], color=color, lw=0.6, alpha=0.6)
        if not r["backscattered"][i]:
            ax.plot(*track[-1], "o", color=color, ms=4, mec="white", mew=0.5)
    ax2.clear()
    n = int(IONS * (i + 1) / N)
    for s, color in COLORS.items():
        r = runs[s]
        z = r["z"][:n][~r["backscattered"][:n]]
        ax2.plot(centres, implant.concentration(z, DOSE, n, edges) / 1e19, color=color,
                 label=f"{s}: mean depth {z.mean():.0f} nm")
    ax2.set(xlim=(0, 340), ylim=(0, 3), xlabel="depth [nm]", ylabel="10¹⁹ atoms / cm³",
            title=f"Dopant profile, dose 10¹⁴ cm⁻² ({n} ions)")
    ax2.legend(loc="upper right")


fig.subplots_adjust(top=0.82, bottom=0.14, left=0.08, right=0.97, wspace=0.22)
save_gif(fig, update, N, "05_ion_implantation")
