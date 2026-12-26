"""Teach a classifier to name wafer defect patterns, one training set at a time."""
import numpy as np
from matplotlib.colors import ListedColormap
from style import BLUE, INK, ORANGE, plt, picture, save_gif
from ml import wafer_maps as wm

SIZES, SEEDS = [12, 24, 48, 96, 200, 400, 800, 1600], 3
test_x, test_y = wm.make_dataset(1500, seed=99)
test_f = np.array([wm.features(w) for w in test_x])
shown = [int(np.flatnonzero(test_y == k)[j]) for j in (0, 1) for k in range(6)]
accuracy, guesses = {"raw map": [], "rotation-invariant features": []}, []
for n in SIZES:
    scores = []
    for seed in range(SEEDS):
        x, y = wm.make_dataset(n, seed)
        f = np.array([wm.features(w) for w in x])
        by_map, by_feature = wm.classifier().fit(x, y), wm.classifier().fit(f, y)
        scores.append((by_map.score(test_x, test_y), by_feature.score(test_f, test_y)))
        if seed == 0:
            guesses.append(by_feature.predict(test_f[shown]))
        final = by_feature.predict(test_f)
    for name, value in zip(accuracy, np.mean(scores, axis=0)):
        accuracy[name].append(value)
    print(n, {k: round(v[-1], 3) for k, v in accuracy.items()})
print({c: round(float(np.mean(final[test_y == k] == k)), 2) for k, c in enumerate(wm.CLASSES)})

fig = plt.figure(figsize=(9.6, 4.2))
fig.suptitle("11. ML: name the defect pattern on a wafer", x=0.02, ha="left", fontsize=12,
             fontweight="bold")
grid = fig.add_gridspec(2, 9, left=0.02, right=0.98, top=0.8, bottom=0.13, wspace=0.12, hspace=0.35)
axes = [fig.add_subplot(grid[r, c]) for r in range(2) for c in range(6)]
curve = fig.add_subplot(grid[:, 6:])
box = curve.get_position()
curve.set_position([box.x0 + 0.04, box.y0, box.width - 0.04, box.height])
CMAP = ListedColormap(["#ffffff", "#b6d5f8", "#0e3d7e"])


def update(i):
    for ax, wafer, guess in zip(axes, shown, guesses[i]):
        ax.clear()
        picture(ax)
        image = np.zeros(wm.SHAPE)
        image[wm.ROW, wm.COL] = 1 + test_x[wafer]
        ax.imshow(image, cmap=CMAP, vmin=0, vmax=2, interpolation="nearest")
        ok = guess == test_y[wafer]
        ax.set_title(f"{'✓' if ok else '✗'} {wm.CLASSES[guess]}", fontsize=9, loc="center",
                     color=INK if ok else "#dc3c3d")
    curve.clear()
    for (name, a), color in zip(accuracy.items(), (ORANGE, BLUE)):
        curve.semilogx(SIZES[: i + 1], a[: i + 1], "o-", color=color, ms=6, mec="white", label=name)
    curve.set(xlim=(9, 2200), ylim=(0, 1), xlabel="labelled training wafers",
              title=f"Test accuracy ({SIZES[i]} wafers)")
    curve.set_xticks([10, 100, 1000])
    curve.set_xticklabels(["10", "100", "1000"])
    curve.legend(loc="lower right", fontsize=8)


save_gif(fig, update, len(SIZES), "11_ml_wafer_maps", fps=1, hold=3)
