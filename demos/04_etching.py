"""Compare wet, reactive-ion and Bosch etching through the same mask."""
import numpy as np
from style import HARDMASK, SILICON, figure, picture, save_gif
from fabsim import etch

N = 12
start, is_mask = etch.make_masked_wafer()
wet, rie, bosch = [start], [start], [start]
for _ in range(N):
    wet.append(etch.etch(wet[-1], is_mask, 0.2, iso=0.1))
    rie.append(etch.etch(rie[-1], is_mask, 0.2, iso=0.02, ion=0.35))
    bosch.append(etch.bosch_cycle(bosch[-1], is_mask))
fig, axes = figure("4. Etching: same mask, three chemistries", ncols=3, size=(8.4, 4.3))
nz, nx = start.shape


def update(i):
    names = ("Wet: isotropic", "RIE: ions + radicals", "Bosch: etch / passivate")
    for ax, phis, name in zip(axes, (wet, rie, bosch), names):
        phi = phis[i]
        ax.clear()
        picture(ax, name)
        ax.contourf(np.where(is_mask, -1, phi), levels=[0, 9], colors=[SILICON])
        ax.contourf(np.where(is_mask, phi, -1), levels=[0, 9], colors=[HARDMASK])
        depth, undercut = etch.profile_metrics(phi, is_mask)
        ax.text(nx / 2, nz + 9, f"depth {depth:.2f} µm, undercut {undercut:.2f} µm", ha="center")
        ax.set(xlim=(0, nx - 1), ylim=(nz + 14, 0))
        ax.set_aspect("equal")


fig.subplots_adjust(top=0.84, bottom=0.03, left=0.02, right=0.98, wspace=0.06)
save_gif(fig, update, N + 1, "04_etching", fps=4, hold=6)
