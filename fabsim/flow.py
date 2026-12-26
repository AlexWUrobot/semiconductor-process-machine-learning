"""Process integration: build an NMOS transistor in cross-section, step by step.

Method: a cellular process emulator. The wafer is a 2D array of material codes, and
each fab step is a small geometric operation (deposit, etch, polish, implant).
Shapes are illustrative and not to scale; the per-step physics is in the other modules.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_dilation, label

MATERIALS = ["air", "p_si", "sti", "gate_ox", "poly", "resist", "n_plus", "spacer",
             "ild", "tungsten", "copper", "exposed"]
CODE = {name: i for i, name in enumerate(MATERIALS)}
SURFACE = 90                                   # row of the original wafer surface


@dataclass
class Frame:
    title: str
    detail: str
    module: str                                # which fabsim module covers the physics
    grid: np.ndarray


class Wafer:
    """Row 0 is the top. Every method is one unit operation."""

    def __init__(self, nx=240, nz=150):
        self.grid = np.zeros((nz, nx), np.int8)
        self.grid[SURFACE:] = CODE["p_si"]
        self.frames = []

    def snap(self, title, detail, module):
        self.frames.append(Frame(title, detail, module, self.grid.copy()))

    def _open_air(self):
        regions, _ = label(self.grid == 0)
        return regions == regions[0, 0]

    def deposit(self, material, thickness):
        """Conformal film on every surface connected to the chamber."""
        yy, xx = np.mgrid[-thickness:thickness + 1, -thickness:thickness + 1]
        ball = yy ** 2 + xx ** 2 <= thickness ** 2 + 1
        grown = binary_dilation(self.grid > 0, ball) & self._open_air()
        self.grid[grown] = CODE[material]

    def spin_on(self, material, top_row):
        """Planarising fill up to a given row."""
        fill = self._open_air()
        fill[:top_row] = False
        self.grid[fill] = CODE[material]

    def etch(self, materials, depth, columns=None):
        """Vertical etch of the listed materials; stops on anything else."""
        codes = [CODE[m] for m in materials]
        columns = range(self.grid.shape[1]) if columns is None else np.flatnonzero(columns)
        for x in columns:
            col = self.grid[:, x]
            z = int(np.argmax(col > 0))
            for row in range(z, min(z + depth, len(col))):
                if col[row] not in codes:
                    break
                col[row] = 0

    def expose(self, columns):
        """Lithography: light changes the resist in the open columns."""
        area = (self.grid == CODE["resist"]) & columns[None, :]
        self.grid[area] = CODE["exposed"]

    def strip(self, *materials):
        """Selective removal of materials wherever they are."""
        self.grid[np.isin(self.grid, [CODE[m] for m in materials])] = 0

    def cmp(self, row):
        self.grid[:row] = 0

    def implant(self, depth, screen=6):
        """Dope silicon that is covered by no more than `screen` cells of film."""
        for x in range(self.grid.shape[1]):
            col = self.grid[:, x]
            film = np.count_nonzero(col[:SURFACE])
            if film <= screen and col[SURFACE] == CODE["p_si"]:
                col[SURFACE:SURFACE + depth] = CODE["n_plus"]

    def drive_in(self, cells):
        """Anneal: the junction spreads into neighbouring p-type silicon."""
        n = self.grid == CODE["n_plus"]
        self.grid[binary_dilation(n, iterations=cells) & (self.grid == CODE["p_si"])] = CODE["n_plus"]


def build_mosfet():
    """Run the full flow and return a list of Frames."""
    w = Wafer()
    x = np.arange(w.grid.shape[1])
    between = lambda a, b: (x >= a) & (x < b)
    trench = between(12, 40) | between(200, 228)
    gate = between(106, 134)
    contacts = between(62, 74) | between(166, 178)

    def pattern(top_row, open_columns, name):
        w.spin_on("resist", top_row)
        w.snap("Lithography: coat", f"Spin on photoresist for the {name} layer", "lithography")
        w.expose(open_columns)
        w.snap("Lithography: expose", f"193 nm light through the {name} mask", "lithography")
        w.strip("exposed")
        w.snap("Lithography: develop", "Developer removes the exposed resist", "lithography")

    w.snap("Bare wafer", "p-type silicon sliced from a Czochralski ingot", "crystal")
    pattern(SURFACE - 14, trench, "isolation")
    w.etch(["p_si"], 26, trench)
    w.strip("resist")
    w.snap("Trench etch", "RIE cuts shallow trenches between devices", "etch")
    w.deposit("sti", 28)
    w.snap("Oxide fill", "CVD oxide fills the trenches", "deposition")
    w.cmp(SURFACE)
    w.snap("CMP", "Polish back: shallow trench isolation is done", "cmp")
    active = w.grid[SURFACE] == CODE["p_si"]
    w.grid[SURFACE - 3:SURFACE, active] = CODE["gate_ox"]
    w.snap("Gate oxidation", "Dry O2 grows the thin gate dielectric", "oxidation")
    w.deposit("poly", 20)
    w.snap("Polysilicon deposition", "LPCVD gate electrode film", "deposition")
    pattern(SURFACE - 38, ~gate, "gate")
    w.etch(["poly"], 40, ~gate)
    w.etch(["gate_ox"], 4, ~gate)
    w.strip("resist")
    w.snap("Gate etch", "Anisotropic RIE defines the channel length", "etch")
    w.implant(10)
    w.snap("Source/drain implant", "As+ ions; the gate masks its own channel", "implant")
    w.drive_in(3)
    w.snap("Activation anneal", "A spike anneal activates dopants, limiting diffusion", "diffusion")
    w.deposit("spacer", 8)
    w.etch(["spacer"], 9)
    w.snap("Spacer", "Blanket nitride plus vertical etch leaves sidewalls", "etch")
    w.spin_on("ild", SURFACE - 45)
    w.snap("Interlayer dielectric", "Insulator deposited, then planarised by CMP", "cmp")
    pattern(SURFACE - 58, contacts, "contact")
    w.etch(["ild"], 60, contacts)
    w.strip("resist")
    w.snap("Contact etch", "High-aspect-ratio holes land on source and drain", "etch")
    w.deposit("tungsten", 8)
    w.snap("Tungsten fill", "Conformal CVD fills the contact holes", "deposition")
    w.cmp(SURFACE - 45)
    w.snap("Tungsten CMP", "Only the plugs remain", "cmp")
    w.spin_on("ild", SURFACE - 62)
    lines = between(50, 86) | between(154, 190)
    w.etch(["ild"], 17, lines)
    w.snap("Metal 1 trench", "Damascene trenches cut in a second dielectric", "etch")
    w.deposit("copper", 18)
    w.cmp(SURFACE - 62)
    w.snap("Copper metal 1", "Copper fill and CMP: the transistor is wired", "cmp")
    return w.frames
