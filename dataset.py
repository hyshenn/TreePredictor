import json
import math
import random
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------------
# Tree definitions
# ---------------------------------------------------------------------------
# trunk_h is the normal-sized tree. Some variants (fancy oak, mega spruce,
# mega jungle) roll their own bigger heights, like the real game does.
TREE_SPECS = {
    "oak":            {"trunk_h": (4, 6),  "variant": "standard"},
    "birch":          {"trunk_h": (5, 7),  "variant": "standard"},
    "spruce":         {"trunk_h": (6, 10), "variant": "pine"},
    "jungle":         {"trunk_h": (5, 11), "variant": "vines"},
    "acacia":         {"trunk_h": (5, 8),  "variant": "savanna"},
    "dark_oak":       {"trunk_h": (6, 9),  "variant": "thick_canopy"},
    "mangrove":       {"trunk_h": (5, 9),  "variant": "roots"},
    "cherry":         {"trunk_h": (5, 8),  "variant": "cherry"},
    "pale_oak":       {"trunk_h": (6, 9),  "variant": "thick_canopy"},
    "azalea":         {"trunk_h": (4, 6),  "variant": "azalea"},
    "crimson_fungus": {"trunk_h": (5, 12), "variant": "fungus"},
    "warped_fungus":  {"trunk_h": (5, 12), "variant": "fungus"},
}

# Blocks that can show up around any tree (new ones are appended at the end so
# the old IDs never move)
SHARED_BLOCKS = [
    "roots", "hanging_roots", "vine", "shroomlight", "moss_block",
    "dirt", "podzol", "rooted_dirt", "mud",
    "cocoa", "bee_nest", "pink_petals", "moss_carpet", "propagule",
    "weeping_vines", "twisting_vines", "flowering_azalea_leaves",
    "pale_hanging_moss", "pale_moss_carpet", "creaking_heart",
]

# ID 0 is padding. Every tree type gets its OWN log ID and leaves ID.
BLOCK_LABELS = ["air"]
for _tree_name in TREE_SPECS:
    BLOCK_LABELS.append(f"{_tree_name}_log")
    BLOCK_LABELS.append(f"{_tree_name}_leaves")
BLOCK_LABELS += SHARED_BLOCKS
LABEL_TO_ID = {name: i for i, name in enumerate(BLOCK_LABELS)}
NUM_BLOCKS = len(BLOCK_LABELS)  # model.py needs this: np.eye(NUM_BLOCKS), Dense(NUM_BLOCKS + 3, ...)

# ---------------------------------------------------------------------------
# "Roughness" knobs
# ---------------------------------------------------------------------------
NEIGHBOR_CHANCE = 0.15   # a second tree of the same type growing right next to it (overlapping canopies)
CHOP_CHANCE = 0.04       # someone chopped the trunk, leaves are left floating
BITE_CHANCE = 0.07       # chunk of the canopy missing (explosion / player / creeper)
MAX_LEAF_DECAY = 0.04    # every tree loses a random 0-4% of its leaves
BEE_NEST_CHANCE = 0.05

CARDINALS = [(1, 0), (-1, 0), (0, 1), (0, -1)]
DIRS8 = CARDINALS + [(1, 1), (1, -1), (-1, 1), (-1, -1)]


# ---------------------------------------------------------------------------
# Canvas: a sparse block grid with helpers for the shapes trees are made of
# ---------------------------------------------------------------------------
class Canvas:
    def __init__(self, rng):
        self.rng = rng
        self.grid = {}
        self.ox = self.oy = self.oz = 0  # offset of the tree currently being built

    def _key(self, x, y, z):
        return (int(x) + self.ox, int(y) + self.oy, int(z) + self.oz)

    def put(self, x, y, z, name, overwrite=False):
        k = self._key(x, y, z)
        if overwrite or k not in self.grid:
            self.grid[k] = LABEL_TO_ID[name]

    def free(self, x, y, z):
        return self._key(x, y, z) not in self.grid

    def log(self, x, y, z, name):
        self.put(x, y, z, name, overwrite=True)

    def layer(self, cx, y, cz, r, leaf, corner_cut=1.0, drop=0.0, size=1):
        """Flat square of leaves. size=2 makes it fit a 2x2 trunk.
        corner_cut = chance each corner block is removed (vanilla does 50%)."""
        lo, hi = -r, r + size - 1
        for dx in range(lo, hi + 1):
            for dz in range(lo, hi + 1):
                corner = dx in (lo, hi) and dz in (lo, hi)
                if r > 0 and corner and self.rng.random() < corner_cut:
                    continue
                if drop and self.rng.random() < drop:
                    continue
                self.put(cx + dx, y, cz + dz, leaf)

    def blob(self, cx, cy, cz, rx, ry, rz, leaf, drop=0.08, rough=0.25):
        """Lumpy ellipsoid of leaves: the surface is noisy so it's never a clean ball."""
        for dx in range(-rx - 1, rx + 2):
            for dy in range(-ry - 1, ry + 2):
                for dz in range(-rz - 1, rz + 2):
                    d = (dx / (rx + 0.5)) ** 2 + (dy / (ry + 0.5)) ** 2 + (dz / (rz + 0.5)) ** 2
                    if d <= 1.0 + self.rng.uniform(-rough, rough) and self.rng.random() >= drop:
                        self.put(cx + dx, cy + dy, cz + dz, leaf)

    def limb(self, x, y, z, dx, dz, length, log, up=1.0):
        """Staircase branch that alternates x/z steps (so diagonals stay connected)."""
        axes = [a for a in ((dx, 0), (0, dz)) if a != (0, 0)]
        for i in range(length):
            ax = axes[i % len(axes)]
            x += ax[0]
            z += ax[1]
            if self.rng.random() < up:
                y += 1
            self.log(x, y, z, log)
        return x, y, z

    def drape(self, leaf, block, p, max_len):
        """Hang vines / moss / propagules / weeping vines below exposed leaves."""
        leaf_id, bid = LABEL_TO_ID[leaf], LABEL_TO_ID[block]
        for (x, y, z), v in list(self.grid.items()):
            if v == leaf_id and (x, y - 1, z) not in self.grid and self.rng.random() < p:
                for i in range(1, self.rng.randint(1, max_len) + 1):
                    if y - i < 0 or (x, y - i, z) in self.grid:
                        break
                    self.grid[(x, y - i, z)] = bid

    def side_vines(self, cells, block, p):
        """Vines stuck to the side of trunk blocks, hanging downward."""
        for (x, y, z) in cells:
            for dx, dz in CARDINALS:
                nx, nz = x + dx, z + dz
                if self.free(nx, y, nz) and self.rng.random() < p:
                    for i in range(self.rng.randint(1, 4)):
                        if y - i < 0 or not self.free(nx, y - i, nz):
                            break
                        self.put(nx, y - i, nz, block)

    def recolor(self, frm, to, p):
        f, t = LABEL_TO_ID[frm], LABEL_TO_ID[to]
        for k, v in list(self.grid.items()):
            if v == f and self.rng.random() < p:
                self.grid[k] = t


def trunk(c, h, log, thick=False, ground="dirt"):
    offs = [(0, 0), (1, 0), (0, 1), (1, 1)] if thick else [(0, 0)]
    cells = []
    for ox, oz in offs:
        if ground:
            c.put(ox, -1, oz, ground)
        for y in range(h):
            c.log(ox, y, oz, log)
            cells.append((ox, y, oz))
    return cells


def maybe_nest(c, h):
    if c.rng.random() < BEE_NEST_CHANCE:
        dx, dz = c.rng.choice(CARDINALS)
        c.put(dx, c.rng.randint(max(2, h - 3), h - 1), dz, "bee_nest", overwrite=True)


# ---------------------------------------------------------------------------
# Tree builders (one per variant)
# ---------------------------------------------------------------------------
def standard_canopy(c, cx, top, cz, leaf):
    """Vanilla oak/birch canopy: 2 wide layers (5x5) under 2 narrow ones (3x3), corners 50% random."""
    for y in range(top - 3, top + 1):
        off = y - top
        r = 1 - int(off / 2)
        c.layer(cx, y, cz, r, leaf, corner_cut=1.0 if off == 0 else 0.5, drop=0.03)


def fancy_oak(c, log, leaf):
    big_h = c.rng.randint(8, 13)
    lx, lz = c.rng.choice(CARDINALS)
    x = z = 0
    c.put(0, -1, 0, "dirt")
    path = {}
    for y in range(big_h):
        if y >= big_h // 2 and c.rng.random() < 0.25:
            x += lx
            z += lz
        c.log(x, y, z, log)
        path[y] = (x, z)
    ends = []
    for _ in range(c.rng.randint(3, 5)):
        sy = c.rng.randint(big_h // 2, big_h - 2)
        dx, dz = c.rng.choice(DIRS8)
        bx, bz = path[sy]
        ends.append(c.limb(bx, sy, bz, dx, dz, c.rng.randint(2, 4), log, up=0.6))
    for ex, ey, ez in ends:
        c.blob(ex, ey, ez, 2, 1, 2, leaf)
    c.blob(x, big_h, z, 3, 2, 3, leaf)


def standard(c, tt, h):
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    if tt == "oak" and c.rng.random() < 0.10:
        return fancy_oak(c, log, leaf)
    trunk(c, h, log)
    standard_canopy(c, 0, h, 0, leaf)
    maybe_nest(c, h)


def pine(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    if rng.random() < 0.20:  # mega spruce: 2x2 trunk, podzol floor
        H = rng.randint(13, 20)
        trunk(c, H, log, thick=True, ground="podzol")
        for dx in range(-3, 5):
            for dz in range(-3, 5):
                if rng.random() < 0.45:
                    c.put(dx, -1, dz, "podzol")
        bare, rmax, r, size, top = rng.randint(3, 5), rng.randint(3, 5), 0, 2, H + 2
    else:
        trunk(c, h, log, ground="podzol" if rng.random() < 0.3 else "dirt")
        bare, rmax, r, size, top = rng.randint(1, 3), rng.randint(2, 3), rng.randint(0, 1), 1, h + 1
    for y in range(top, bare, -1):  # radius pattern 0,1,2,3,1,2,3... like vanilla
        c.layer(0, y, 0, r, leaf, corner_cut=1.0, drop=0.05, size=size)
        r = 1 if r >= rmax else r + 1


def vines(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    if rng.random() < 0.30:  # mega jungle
        H = rng.randint(12, 22)
        cells = trunk(c, H, log, thick=True)
        c.blob(0, H, 0, 4, 2, 4, leaf)
        for _ in range(rng.randint(2, 4)):
            sy = rng.randint(H // 2, H - 3)
            sx, _, sz = rng.choice(cells)
            dx, dz = rng.choice(DIRS8)
            ex, ey, ez = c.limb(sx, sy, sz, dx, dz, rng.randint(2, 4), log, up=0.6)
            c.blob(ex, ey, ez, 3, 1, 3, leaf)
        top = H
    else:
        cells = trunk(c, h, log)
        c.blob(0, h - 1, 0, 3, 2, 3, leaf, drop=0.1)
        top = h
    for _ in range(rng.randint(0, 3)):  # cocoa pods on the trunk
        cx, _, cz = rng.choice(cells)
        dx, dz = rng.choice(CARDINALS)
        c.put(cx + dx, rng.randint(2, max(2, min(6, top - 2))), cz + dz, "cocoa")
    c.side_vines(cells, "vine", 0.30)
    c.drape(leaf, "vine", 0.12, 4)


def savanna(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    lean = rng.choice(CARDINALS)
    bend = max(2, h - rng.randint(2, 4))
    x = z = 0
    path = []
    c.put(0, -1, 0, "dirt")
    for y in range(h):
        if y >= bend:
            x += lean[0]
            z += lean[1]
        c.log(x, y, z, log)
        path.append((x, z))
    c.layer(x, h - 1, z, 3, leaf, 1.0, 0.06)
    c.layer(x, h, z, 2, leaf, 1.0, 0.05)
    if rng.random() < 0.85:  # second fork going another way
        y2 = rng.randint(max(1, bend - 2), max(1, h - 3))
        d2 = rng.choice([d for d in CARDINALS if d != lean])
        bx, bz = path[y2]
        ex, ey, ez = c.limb(bx, y2, bz, d2[0], d2[1], rng.randint(2, 4), log, up=1.0)
        c.layer(ex, ey, ez, 2, leaf, 1.0, 0.05)
        c.layer(ex, ey + 1, ez, 1, leaf, 1.0, 0.0)


def thick_canopy(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    pale = tt == "pale_oak"
    cells = trunk(c, h, log, thick=True)
    c.layer(0, h - 2, 0, 2, leaf, 1.0, 0.08, size=2)
    c.layer(0, h - 1, 0, 3, leaf, 0.7, 0.06, size=2)
    c.layer(0, h, 0, 3, leaf, 0.7, 0.06, size=2)
    c.layer(0, h + 1, 0, 2, leaf, 1.0, 0.05, size=2)
    c.layer(0, h - 3, 0, 3, leaf, 1.0, 0.82, size=2)  # sparse drooping edge
    for _ in range(rng.randint(1, 3)):  # crooked branch stubs
        sx, _, sz = rng.choice(cells)
        dx, dz = rng.choice(DIRS8)
        c.limb(sx, h - 2, sz, dx, dz, rng.randint(1, 2), log, up=0.5)
    if pale:
        if rng.random() < 0.15:
            c.put(0, rng.randint(2, h - 3), 0, "creaking_heart", overwrite=True)
        c.drape(leaf, "pale_hanging_moss", 0.12, 4)
        for dx in range(-4, 6):
            for dz in range(-4, 6):
                if rng.random() < 0.12:
                    c.put(dx, 0, dz, "pale_moss_carpet")


def roots(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    x = z = 0
    path = {}
    for y in range(h):
        if y > h // 2 and rng.random() < 0.25:
            if rng.random() < 0.5:
                x += rng.choice([-1, 1])
            else:
                z += rng.choice([-1, 1])
        c.log(x, y, z, log)
        path[y] = (x, z)
    for _ in range(rng.randint(3, 6)):  # prop roots arching into the mud
        ang = rng.uniform(0, 2 * math.pi)
        for r in range(1, rng.randint(2, 4) + 1):
            rx, rz = int(round(math.cos(ang) * r)), int(round(math.sin(ang) * r))
            ry = max(-2, 1 - r)
            c.put(rx, ry, rz, "mud" if ry <= -1 and rng.random() < 0.35 else "roots", overwrite=True)
    for dx in range(-3, 4):
        for dz in range(-3, 4):
            if dx * dx + dz * dz <= 9 and rng.random() < 0.5:
                c.put(dx, -1, dz, "mud")
    for _ in range(rng.randint(1, 3)):
        by = rng.randint(max(2, h - 4), h - 1)
        bx, bz = path[by]
        dx, dz = rng.choice(DIRS8)
        ex, ey, ez = c.limb(bx, by, bz, dx, dz, rng.randint(2, 3), log, up=0.6)
        c.blob(ex, ey, ez, 2, 1, 2, leaf)
    c.blob(x, h, z, 3, 1, 3, leaf, drop=0.1)
    c.drape(leaf, "propagule", 0.06, 1)
    c.drape(leaf, "vine", 0.05, 4)


def cherry(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    x = z = 0
    path = {}
    c.put(0, -1, 0, "dirt")
    for y in range(h):
        if y > h // 2 and rng.random() < 0.2:
            dx, dz = rng.choice(CARDINALS)
            x += dx
            z += dz
        c.log(x, y, z, log)
        path[y] = (x, z)
    ends = []
    for dx, dz in rng.sample(DIRS8, rng.randint(2, 3)):
        sy = rng.randint(max(2, h - 3), h - 1)
        bx, bz = path[sy]
        ends.append(c.limb(bx, sy, bz, dx, dz, rng.randint(3, 5), log, up=0.5))
    for ex, ey, ez in ends:
        c.blob(ex, ey + 1, ez, 3, 1, 3, leaf, drop=0.12, rough=0.3)
    c.blob(x, h, z, 3, 2, 3, leaf)
    for dx in range(-5, 6):  # fallen petals on the ground
        for dz in range(-5, 6):
            if rng.random() < 0.08:
                c.put(dx, 0, dz, "pink_petals")
    maybe_nest(c, h)


def azalea(c, tt, h):
    rng = c.rng
    log, leaf = f"{tt}_log", f"{tt}_leaves"
    x = z = 0
    for y in range(h):
        if y >= 2 and rng.random() < 0.3:
            dx, dz = rng.choice(CARDINALS)
            x += dx
            z += dz
        c.log(x, y, z, log)
    c.blob(x, h - 1, z, 3, 2, 3, leaf, drop=0.10)
    for _ in range(rng.randint(1, 2)):
        c.blob(x + rng.choice([-2, 2]), h - 2, z + rng.choice([-2, 2]), 2, 1, 2, leaf, drop=0.1)
    c.recolor(leaf, "flowering_azalea_leaves", 0.30)
    for dx in range(-1, 2):  # rooted dirt with hanging roots below it
        for dz in range(-1, 2):
            if (dx, dz) == (0, 0) or rng.random() < 0.5:
                c.put(dx, -1, dz, "rooted_dirt")
                if rng.random() < 0.6:
                    c.put(dx, -2, dz, "hanging_roots")
    for dx in range(-3, 4):
        for dz in range(-3, 4):
            if 2 < dx * dx + dz * dz <= 9 and rng.random() < 0.45:
                c.put(dx, -1, dz, "moss_block")
                if rng.random() < 0.5:
                    c.put(dx, 0, dz, "moss_carpet")


def fungus(c, tt, h):
    rng = c.rng
    log, wart = f"{tt}_log", f"{tt}_leaves"
    crimson = tt == "crimson_fungus"
    thick = h > 6 and rng.random() < 0.15
    cells = trunk(c, h, log, thick=thick, ground=None)
    if crimson:  # wide flat cap with a drooping rim
        c.layer(0, h - 2, 0, 3, wart, 1.0, 0.70)
        c.layer(0, h - 1, 0, 3, wart, 1.0, 0.05)
        c.layer(0, h, 0, 3, wart, 1.0, 0.03)
        c.layer(0, h + 1, 0, 2, wart, 0.5, 0.05)
        low = h - 2
    else:        # bulbous cap
        c.layer(0, h - 1, 0, 2, wart, 1.0, 0.05)
        c.layer(0, h, 0, 3, wart, 1.0, 0.03)
        c.layer(0, h + 1, 0, 3, wart, 1.0, 0.03)
        c.layer(0, h + 2, 0, 2, wart, 1.0, 0.05)
        low = h - 1
    trunk_xz = {(x, z) for x, _, z in cells}
    for _ in range(rng.randint(2, 6)):
        dx, dz = rng.randint(-2, 2), rng.randint(-2, 2)
        if (dx, dz) not in trunk_xz:
            c.put(dx, low, dz, "shroomlight", overwrite=True)
    if crimson:
        c.drape(wart, "weeping_vines", 0.20, 5)
    else:
        for dx in range(-4, 5):
            for dz in range(-4, 5):
                if rng.random() < 0.06:
                    c.put(dx, 0, dz, "twisting_vines")


BUILDERS = {
    "standard": standard,
    "pine": pine,
    "vines": vines,
    "savanna": savanna,
    "thick_canopy": thick_canopy,
    "roots": roots,
    "cherry": cherry,
    "azalea": azalea,
    "fungus": fungus,
}


# ---------------------------------------------------------------------------
# Wear and tear
# ---------------------------------------------------------------------------
def weather(c, tree_type):
    rng = c.rng
    log_id = LABEL_TO_ID[f"{tree_type}_log"]
    leaf_ids = {LABEL_TO_ID[n] for n in BLOCK_LABELS if n.endswith("_leaves")}

    decay = rng.uniform(0, MAX_LEAF_DECAY)
    for k, v in list(c.grid.items()):
        if v in leaf_ids and rng.random() < decay:
            del c.grid[k]

    r = rng.random()
    if r < CHOP_CHANCE:  # trunk cut partway up, canopy left floating
        cut = rng.randint(1, 4)
        for k, v in list(c.grid.items()):
            if v == log_id and k[1] > cut:
                del c.grid[k]
    elif r < CHOP_CHANCE + BITE_CHANCE:  # chunk bitten out of the tree
        cands = [k for k, v in c.grid.items() if k[1] >= 2 and v != log_id]
        if cands:
            bx, by, bz = rng.choice(cands)
            rad = rng.choice([1, 2])
            for k, v in list(c.grid.items()):
                if v != log_id and (k[0] - bx) ** 2 + (k[1] - by) ** 2 + (k[2] - bz) ** 2 <= rad * rad + 1:
                    del c.grid[k]


def build_tree_items(tree_type: str, rng: random.Random):
    spec = TREE_SPECS[tree_type]
    c = Canvas(rng)
    BUILDERS[spec["variant"]](c, tree_type, rng.randint(*spec["trunk_h"]))

    if rng.random() < NEIGHBOR_CHANCE:  # crowded forest: overlapping neighbour, maybe on uneven ground
        c.ox = rng.choice([-1, 1]) * rng.randint(3, 6)
        c.oz = rng.choice([-1, 1]) * rng.randint(3, 6)
        c.oy = rng.choice([-1, 0, 0, 1])
        BUILDERS[spec["variant"]](c, tree_type, rng.randint(*spec["trunk_h"]))
        c.ox = c.oy = c.oz = 0

    weather(c, tree_type)

    return [
        {"block_label": lbl_id, "block_position": [x, y, z]}
        for (x, y, z), lbl_id in sorted(c.grid.items())
    ]


def generate_dataset(samples_per_type: int = 250, seed: int = 42, out_dir: str = "tree_dataset"):
    rng = random.Random(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tree_names = list(TREE_SPECS.keys())
    label_to_class = {name: i for i, name in enumerate(tree_names)}

    jsonl_path = out_path / "trees_2input.jsonl"
    all_samples = []
    max_len = 0

    with jsonl_path.open("w", encoding="utf-8") as f:
        for t_name in tree_names:
            for _ in range(samples_per_type):
                items = build_tree_items(t_name, rng)
                max_len = max(max_len, len(items))
                record = {
                    "tree_type": t_name,
                    "class_id": label_to_class[t_name],
                    "items": items,
                }
                all_samples.append(record)
                f.write(json.dumps(record) + "\n")

    n_samples = len(all_samples)
    x_data = np.zeros((n_samples, max_len, 4), dtype=np.float32)
    y_data = np.zeros((n_samples,), dtype=np.int64)

    for i, rec in enumerate(all_samples):
        y_data[i] = rec["class_id"]
        for j, it in enumerate(rec["items"]):
            x_data[i, j, 0] = float(it["block_label"])
            x_data[i, j, 1:4] = np.asarray(it["block_position"], dtype=np.float32)

    np.savez_compressed(
        out_path / "trees_2input.npz",
        X=x_data,
        y=y_data,
        tree_types=np.array(tree_names),
        block_labels=np.array(BLOCK_LABELS),
    )
    print(f"Saved {n_samples} trees to {jsonl_path} and trees_2input.npz (X shape={x_data.shape})")
    print(f"Block IDs used: 0 to {NUM_BLOCKS - 1}  ->  NUM_BLOCKS = {NUM_BLOCKS}")


if __name__ == "__main__":
    generate_dataset(samples_per_type=1000)