"""Shrink a layout until the 193 nm immersion scanner can no longer print it."""
import numpy as np
from style import BLUE, BLUES, INK, MUTED, figure, picture, save_gif
from fabsim import lithography as litho

N, NPIX = 40, 160
cds = np.linspace(110, 34, N)


def layout(cd):
    """Clear (1) shapes on a dark mask; the cell is 10 CD wide."""
    m = np.zeros((NPIX, NPIX))
    u = NPIX // 10
    for k in (1, 3, 5):
        m[u:6 * u, k * u:(k + 1) * u] = 1           # dense lines
    m[u:9 * u, 7 * u:8 * u] = 1                     # long line
    m[7 * u:8 * u, u:6 * u] = 1                     # horizontal bar
    return m, 10 * cd / NPIX


fig, axes = figure("3. Lithography: 193 nm immersion, NA 1.35", ncols=4, size=(9.6, 3.5))
result = []
for cd in cds:
    mask, px = layout(cd)
    image = litho.acid_diffusion(litho.aerial_image(mask, px), px, 5.0)
    # Contrast is measured on an endless grating with the same line width.
    grating = np.repeat([[0.0, 1.0]], 32, axis=1).reshape(1, 64)
    lines = litho.aerial_image(grating, cd / 32, source=litho.source_points(n=41))
    result.append((mask, image, litho.contrast(litho.acid_diffusion(lines, cd / 32, 5.0))))
k1 = litho.k1_factor(cds)


def update(i):
    mask, image, _ = result[i]
    for ax, data, title, vmax in (
            (axes[0], mask, f"Mask, CD = {cds[i]:.0f} nm", 1),
            (axes[1], image, "Light at the wafer", 1.1),
            (axes[2], ~litho.develop(image), "Resist opened", 1)):
        ax.clear()
        picture(ax, title)
        ax.imshow(data, cmap=BLUES, vmin=0, vmax=vmax)
    ax = axes[3]
    ax.clear()
    ax.plot(k1[: i + 1], [r[2] for r in result[: i + 1]], color=BLUE)
    ax.axvline(0.25, color=MUTED, lw=1, ls="--")
    ax.text(0.265, 0.93, "k₁ = 0.25", ha="right", color=INK, fontsize=7.5)
    ax.set(xlim=(0.8, 0.2), ylim=(0, 1), xlabel="k₁ = CD · NA / λ", title="Dense-line contrast")


fig.subplots_adjust(top=0.78, bottom=0.16, left=0.02, right=0.98, wspace=0.16)
save_gif(fig, update, N, "03_lithography")
