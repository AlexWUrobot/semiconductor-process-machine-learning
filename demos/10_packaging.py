"""Pulse a hot spot on a packaged die and watch the heat spread."""
import numpy as np
from style import BLUE, BLUES, INK, ORANGE, figure, save_gif
from fabsim.packaging import PackageThermal

N, DT, PERIOD = 60, 0.01, 0.4
pkg = PackageThermal()
base = pkg.power_map(30.0)
burst = base + pkg.power_map(300.0, 5.0, 7.0)
fields = list(pkg.transient(lambda t: burst if t % PERIOD < PERIOD / 2 else base, DT, N))
times = DT * np.arange(1, N + 1)
hot = [f[0, 50:70].max() for f in fields]
cool = [f[0, 150] for f in fields]
peak = max(hot)
fig, (ax, ax2) = figure("10. Packaging: a hot spot under a copper heat spreader", size=(8.8, 3.6))
im = ax.imshow(fields[0], cmap=BLUES, vmin=0, vmax=peak, origin="lower", aspect="auto",
               extent=(0, 20, 0, pkg.nz * 0.1))
bar = fig.colorbar(im, ax=ax, pad=0.02)
bar.set_label("rise above ambient [K]")
bar.outline.set_visible(False)
ax.grid(False)
for y, name, ty in ((0, "die", 0.35), (0.7, "TIM", 0.75), (0.8, "copper spreader", 1.8)):
    ax.axhline(y, color="white", lw=1)
    ax.text(19.7, ty, name, ha="right", va="center", fontsize=7.5,
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
ax.set(xlabel="position [mm]", ylabel="height [mm]")


def update(i):
    im.set_data(fields[i])
    on = (times[i] % PERIOD) < PERIOD / 2
    ax.set_title(f"t = {times[i] * 1e3:.0f} ms, hot spot {'ON' if on else 'off'}")
    ax2.clear()
    ax2.plot(times[: i + 1] * 1e3, hot[: i + 1], color=ORANGE, label="at the hot spot")
    ax2.plot(times[: i + 1] * 1e3, cool[: i + 1], color=BLUE, label="far side of the die")
    ax2.set(xlim=(0, times[-1] * 1e3), ylim=(0, peak * 1.35), xlabel="time [ms]",
            title="Die temperature rise [K]")
    ax2.legend(loc="upper left")


fig.subplots_adjust(top=0.8, bottom=0.15, left=0.07, right=0.97, wspace=0.16)
save_gif(fig, update, N, "10_packaging")
