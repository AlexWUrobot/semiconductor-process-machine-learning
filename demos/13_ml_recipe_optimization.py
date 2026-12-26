"""Tune a plasma etch with Bayesian optimisation, against random search."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from style import BLUE, HARDMASK, INK, ORANGE, SILICON, figure, picture, save_gif
from ml import recipe_optimization as ro

TRIALS, SEEDS, SHOWN = 30, 12, 0


def study(seed):
    return ro.random_search(TRIALS, seed)[1], ro.bayesian_optimization(TRIALS, seed)


def main():
    with ProcessPoolExecutor(6) as pool:
        runs = list(pool.map(study, range(SEEDS)))
    best = {"random search": np.array([np.minimum.accumulate(r) for r, _ in runs]),
            "Bayesian optimisation": np.array([np.minimum.accumulate(b[1]) for _, b in runs])}
    final = [b[:, -1] for b in best.values()]
    print("median final score", {k: round(float(np.median(b[:, -1])), 2) for k, b in best.items()},
          f"BO better in {np.sum(final[1] < final[0])}/{SEEDS} runs")
    knobs, scores = runs[SHOWN][1]
    fig, (ax, ax2) = figure("13. ML: find a good etch recipe in few trials", size=(8.8, 4.3))
    trial = np.arange(1, TRIALS + 1)
    nz, nx = ro._START.shape

    def update(i):
        k = int(np.argmin(scores[: i + 1]))
        phi, depth, undercut, _ = ro.run_recipe(knobs[k])
        ax.clear()
        picture(ax, f"Best of {i + 1} trials (run {SHOWN + 1})")
        ax.contourf(np.where(ro._MASK, -1, phi), levels=[0, 9], colors=[SILICON])
        ax.contourf(np.where(ro._MASK, phi, -1), levels=[0, 9], colors=[HARDMASK])
        goal = 20 + ro.TARGET * 100 - 0.5
        ax.axhline(goal, color=INK, lw=1, ls="--")
        ax.text(1, goal - 2, "target", fontsize=8)
        ax.text(nx + 5, 45, f"depth {depth:.2f} µm\nundercut {undercut:.2f} µm\n\n"
                + "\n".join(f"{n.split(' [')[0]} {v:.3g} {n.split('[')[1][:-1]}"
                            for n, v in zip(ro.KNOBS, knobs[k])), va="top")
        ax.set(xlim=(0, nx + 55), ylim=(nz * 0.85, 0))
        ax.set_aspect("equal")
        ax2.clear()
        for (name, b), color in zip(best.items(), (ORANGE, BLUE)):
            lo, mid, hi = np.percentile(b[:, : i + 1], [25, 50, 75], axis=0)
            ax2.fill_between(trial[: i + 1], lo, hi, color=color, alpha=0.18, lw=0)
            ax2.plot(trial[: i + 1], mid, color=color, label=name)
        ax2.axvline(5, color="#c2c2c2", lw=1, ls="--")
        ax2.text(5.4, 0.3, "model takes over", fontsize=7.5)
        ax2.set(xlim=(1, TRIALS), ylim=(0, 16), xlabel="wafers used",
                title=f"Best score so far, lower is better\n(median and quartiles, {SEEDS} runs)")
        ax2.legend(loc="upper right")

    fig.subplots_adjust(top=0.8, bottom=0.13, left=0.02, right=0.97, wspace=0.12)
    save_gif(fig, update, TRIALS, "13_ml_recipe_optimization", fps=4, hold=8)


if __name__ == "__main__":
    main()
