"""Fill the same trench by PVD, CVD and ALD."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from style import FILM, INK, SILICON, figure, picture, save_gif
from fabsim import deposition as dep

N, STEP = 28, 0.01
start = dep.make_trench(width=0.24)


def grow(conformality):
    phis = [start]
    for _ in range(N):
        phis.append(dep.deposit(phis[-1], STEP, conformality=conformality))
    return phis


def main():
    with ProcessPoolExecutor(3) as pool:
        runs = dict(zip(dep.CONFORMALITY, pool.map(grow, dep.CONFORMALITY.values())))
    fig, axes = figure("7. Deposition: can the film fill the trench?", ncols=3, size=(8.4, 4.4))
    names = {"PVD": "PVD: line of sight", "CVD": "CVD: mostly conformal", "ALD": "ALD: self-limiting"}
    nz, nx = start.shape

    def update(i):
        for ax, (key, phis) in zip(axes, runs.items()):
            phi = phis[i]
            ax.clear()
            picture(ax, names[key])
            ax.contourf(phi, levels=[0, 9], colors=[FILM])
            ax.contourf(start, levels=[0, 9], colors=[SILICON])
            void = dep.void_area(phi) * 1e6
            status = f"sealed void: {void:.0f} nm²" if void >= 500 else f"film: {i * STEP * 1e3:.0f} nm"
            ax.text(nx / 2, nz + 8, status, ha="center", color=INK)
            ax.set(xlim=(0, nx - 1), ylim=(nz + 12, 0))
            ax.set_aspect("equal")

    fig.subplots_adjust(top=0.84, bottom=0.02, left=0.02, right=0.98, wspace=0.06)
    save_gif(fig, update, N + 1, "07_deposition", fps=6, hold=10)


if __name__ == "__main__":
    main()
