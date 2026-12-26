"""Predict oxide thickness on unmeasured wafers while the thermocouple drifts."""
import numpy as np
from style import AQUA, BLUE, MUTED, ORANGE, figure, save_gif
from ml import virtual_metrology as vm

N, SEEDS = 50, 5
recipe, sensors, true, metrology = vm.run_furnace()
pred = vm.predict_online(recipe, sensors, metrology)
errors = {m: [] for m in vm.MODELS}
for seed in range(SEEDS):
    r, s, t, m = vm.run_furnace(seed=seed)
    for name, p in vm.predict_online(r, s, m).items():
        errors[name].append(vm.rmse(p, t))
for name, e in errors.items():
    print(f"{name}: RMSE {np.mean(e):.1f} nm (runs {min(e):.1f} to {max(e):.1f})")

wafer = np.arange(len(true))
hidden = wafer % vm.EVERY != 0
fig, (ax, ax2) = figure("12. ML: virtual metrology on a drifting furnace", size=(9.2, 3.9),
                        gridspec_kw={"width_ratios": [1.7, 1]})
COLORS = dict(zip(vm.MODELS, (MUTED, AQUA, ORANGE, BLUE)))
names = list(vm.MODELS)
means = [np.mean(errors[m]) for m in names]
ax2.barh(range(4), means, height=0.55, color=[COLORS[m] for m in names])
for k, (name, v) in enumerate(zip(names, means)):
    ax2.text(0, k - 0.42, name, fontsize=8.5)
    ax2.text(v + 0.4, k, f"{v:.1f} nm", va="center")
ax2.set(ylim=(3.5, -0.75), xlim=(0, max(means) * 1.25), yticks=[], xlabel="RMSE [nm], lower is better",
        title=f"Average error, {SEEDS} furnace runs")
ax2.grid(False)


def update(i):
    now = int(len(true) * (i + 1) / N)
    ax.clear()
    ax.axhline(0, color=MUTED, lw=1)
    for name in names[1:]:
        m = (wafer < now) & hidden
        ax.plot(wafer[m], (pred[name] - true)[m], ".", color=COLORS[name], ms=5, label=name)
    ax.axvspan(0, 50, color="#f1f1f1", lw=0)
    ax.text(25, -42, "collecting\ndata", ha="center", color=MUTED, fontsize=8)
    ax.set(xlim=(0, len(true)), ylim=(-48, 48), xlabel="wafer number",
           ylabel="predicted - true thickness [nm]", title="Error on wafers that were never measured")
    ax.legend(loc="upper left", ncol=3, fontsize=8, handletextpad=0.1, columnspacing=1)


fig.subplots_adjust(top=0.82, bottom=0.14, left=0.08, right=0.98, wspace=0.08)
save_gif(fig, update, N, "12_ml_virtual_metrology")
