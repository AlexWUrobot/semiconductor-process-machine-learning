"""Build one NMOS transistor in cross-section, and draw the process-flow diagram."""
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
from style import INK, MUTED, ROOT, picture, plt, save_gif
from fabsim import flow

LOOK = {"air": ("#ffffff", ""), "p_si": ("#c9d1da", "p-type silicon"),
        "sti": ("#9dc8f7", "isolation oxide"), "gate_ox": ("#0e3d7e", "gate oxide"),
        "poly": ("#ec4647", "polysilicon gate"), "resist": ("#f2a600", "photoresist"),
        "n_plus": ("#00a888", "n+ source / drain"), "spacer": ("#9887ef", "nitride spacer"),
        "ild": ("#e4effb", "interlayer dielectric"), "tungsten": ("#5c6670", "tungsten"),
        "copper": ("#e07a3c", "copper"), "exposed": ("#fbe3a8", "exposed resist")}
CMAP = ListedColormap([LOOK[m][0] for m in flow.MATERIALS])
frames = flow.build_mosfet()


def draw(ax, grid):
    ax.imshow(grid, cmap=CMAP, vmin=-0.5, vmax=len(LOOK) - 0.5, interpolation="nearest")


def animate():
    fig, ax = plt.subplots(figsize=(8.4, 4.7))

    def update(i):
        f = frames[i]
        ax.clear()
        picture(ax)
        draw(ax, f.grid)
        ax.text(0, -16, f"{i + 1}/{len(frames)}  {f.title}", fontsize=13, fontweight="bold")
        ax.text(0, -5, f.detail, color=MUTED, fontsize=9.5)
        ax.text(239, -5, f"physics: fabsim/{f.module}.py", ha="right", color=MUTED, fontsize=8)
        used = [m for m in flow.MATERIALS[1:] if (f.grid == flow.CODE[m]).any()]
        ax.legend(handles=[Patch(fc=LOOK[m][0], ec=MUTED, lw=0.5, label=LOOK[m][1]) for m in used],
                  loc="center left", bbox_to_anchor=(1.0, 0.5))

    fig.subplots_adjust(top=0.88, bottom=0.02, left=0.02, right=0.76)
    save_gif(fig, update, len(frames), "00_full_flow", fps=1, hold=3)


def diagram():
    """The process-flow diagram: ten steps, their code and their numerical method."""
    steps = [("1  Crystal growth", "crystal.py", "melt mass-balance ODE"),
             ("2  Oxidation", "oxidation.py", "Deal-Grove law"),
             ("3  Lithography", "lithography.py", "Fourier optics (Abbe)"),
             ("4  Etching", "etch.py", "level set"),
             ("5  Ion implantation", "implant.py", "Monte Carlo collisions"),
             ("6  Annealing", "diffusion.py", "implicit diffusion PDE"),
             ("7  Deposition", "deposition.py", "ray casting + level set"),
             ("8  CMP", "cmp.py", "pattern-density model"),
             ("9  Wafer test", "wafer_test.py", "yield statistics"),
             ("10  Packaging", "packaging.py", "sparse heat equation")]
    slots = [(0, 2), (1, 2), (2, 2), (3, 2), (3, 1), (2, 1), (1, 1), (0, 1), (0, 0), (1, 0)]
    fig, ax = plt.subplots(figsize=(12, 6.6))
    picture(ax)
    w, h, px, py = 2.5, 1.15, 3.05, 1.95
    pos = [(c * px, r * py) for c, r in slots]
    for x0, y0, bw, bh in ((px - 0.2, py - 0.2, 2 * px + w + 0.4, py + h + 0.4),
                           (-0.2, py - 0.2, 2 * px, h + 0.4)):
        ax.add_patch(FancyBboxPatch((x0, y0), bw, bh, fc="#e9f1fc", ec="none",
                                    boxstyle="round,pad=0,rounding_size=0.15"))
    arrow = dict(arrowstyle="-|>", mutation_scale=16, color=MUTED, lw=1.6, shrinkA=0, shrinkB=0)
    for (x0, y0), (x1, y1) in zip(pos, pos[1:]):
        if y0 == y1:
            s = np.sign(x1 - x0)
            a, b = (x0 + (w if s > 0 else 0), y0 + h / 2), (x1 + (0 if s > 0 else w), y1 + h / 2)
        else:
            a, b = (x0 + w / 2, y0), (x1 + w / 2, y1 + h)
        ax.add_patch(FancyArrowPatch(a, b, **arrow))
    for (x, y), (name, code, method) in zip(pos, steps):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.1",
                                    fc="white", ec="#257de0", lw=1.6))
        ax.text(x + 0.15, y + 0.82, name, fontsize=12, fontweight="bold", va="center")
        ax.text(x + 0.15, y + 0.5, method, fontsize=9.5, va="center")
        ax.text(x + 0.15, y + 0.22, f"fabsim/{code}", fontsize=8.5, color=MUTED, va="center",
                family="DejaVu Sans Mono")
    ax.text(px * 2.5 - 0.25, 1.8 * py + 0.02 - 0.18, "steps 2-8 repeat, in varying order, for every layer",
            ha="center", va="center", fontsize=10, color=INK, style="italic")
    inset = ax.inset_axes([2 * px, -0.15, w + px, h + 0.35], transform=ax.transData)
    picture(inset)
    draw(inset, frames[-1].grid[18:])
    inset.set_title("result: a wired NMOS transistor", fontsize=9.5, loc="center")
    ax.set(xlim=(-0.25, 3 * px + w + 0.25), ylim=(-0.2, 2 * py + h + 0.65))
    fig.suptitle("From sand to chip: ten process steps, ten different simulations",
                 x=0.02, ha="left", fontsize=15, fontweight="bold")
    fig.subplots_adjust(top=0.95, bottom=0.01, left=0.015, right=0.985)
    fig.savefig(ROOT / "docs" / "process_flow.png", dpi=130)
    plt.close(fig)
    print("wrote docs/process_flow.png")


if __name__ == "__main__":
    diagram()
    animate()
