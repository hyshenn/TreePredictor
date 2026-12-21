import os
import numpy as np
import system.lib.minescript as ms
from system.lib.minescript import EventQueue
from model import TREE_MODEL, Pooling, make_mask, encode

MODEL_FILE = "TREEMODEL1.npz"   # same folder as this script
MAX_BLOCKS = 419
KEY_C = 6                       # C in this build's key numbering (seen in the event log)
REACH = 50                      # how far away the targeted block can be
DEBUG = False                   # set True to echo every key event

BLOCK_IDS = {
    "oak_log": 1,        "oak_leaves": 2,
    "birch_log": 3,      "birch_leaves": 4,
    "spruce_log": 5,     "spruce_leaves": 6,
    "jungle_log": 7,     "jungle_leaves": 8,
    "acacia_log": 9,     "acacia_leaves": 10,
    "dark_oak_log": 11,  "dark_oak_leaves": 12,
    "mangrove_log": 13,  "mangrove_leaves": 14,
    "cherry_log": 15,    "cherry_leaves": 16,
    "pale_oak_log": 17,  "pale_oak_leaves": 18,
    "azalea_leaves": 20, "flowering_azalea_leaves": 20,
    "crimson_stem": 21,  "nether_wart_block": 22,
    "warped_stem": 23,   "warped_wart_block": 24,
    "mangrove_roots": 25, "muddy_mangrove_roots": 25,
    "hanging_roots": 26,
    "vine": 27,
    "shroomlight": 28,
    "moss_block": 29,
}
LOG_IDS = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}
TREE_NAMES = ["oak", "birch", "spruce", "jungle", "acacia", "dark_oak", "mangrove",
              "cherry", "pale_oak", "azalea", "crimson_fungus", "warped_fungus"]


def region_to_tree(region):
    x0, y0, z0 = region.min_pos
    found = []
    missing = 0
    for x in range(x0, x0 + region.x_length):
        for y in range(y0, y0 + region.y_length):
            for z in range(z0, z0 + region.z_length):
                name = region.get_block(x, y, z)
                if name is None:
                    missing += 1
                    continue
                name = name.replace("minecraft:", "").split("[")[0]
                block_id = BLOCK_IDS.get(name, 0)
                if block_id:
                    found.append((block_id, x, y, z))
    if missing:
        ms.echo(f"Warning: {missing} blocks unavailable (chunk not loaded?)")

    logs = [b for b in found if b[0] in LOG_IDS]
    if not logs:
        return None

    base_y = min(b[2] for b in logs)
    base = [b for b in logs if b[2] == base_y]
    ox = min(b[1] for b in base)
    oz = min(b[3] for b in base)

    tree = np.zeros((1, MAX_BLOCKS, 4), dtype=np.float32)
    rows = [(i, x - ox, y - base_y, z - oz) for i, x, y, z in found][:MAX_BLOCKS]
    tree[0, :len(rows)] = rows
    return tree


def predict(tree):
    mask = make_mask(tree)
    for layer in TREE_MODEL.layers:
        if isinstance(layer, Pooling):
            layer.mask = mask
    scores = TREE_MODEL.forward(encode(tree))[0]
    exps = np.exp(scores - np.max(scores))
    return exps / exps.sum()


def get_point():
    """Block you're looking at, or your own position if you're not looking at one."""
    try:
        target = ms.player_get_targeted_block(REACH)
    except Exception:
        target = None
    if target is not None:
        return tuple(int(v) for v in target.position)
    return tuple(int(np.floor(v)) for v in ms.player_position())


def classify(pos1, pos2):
    lo = tuple(min(a, b) for a, b in zip(pos1, pos2))
    hi = tuple(max(a, b) for a, b in zip(pos1, pos2))
    tree = region_to_tree(ms.get_block_region(lo, hi))
    if tree is None:
        ms.echo("No logs found in region")
        return
    probs = predict(tree)
    top = np.argsort(probs)[::-1][:3]
    ms.echo(f"Predicted: {TREE_NAMES[top[0]]} ({probs[top[0]] * 100:.1f}%)")
    for i in top[1:]:
        ms.echo(f"  then {TREE_NAMES[i]} ({probs[i] * 100:.1f}%)")


def is_c_press(event):
    """Tolerant check: works whether type/action are enums, ints or strings."""
    if "key" not in str(getattr(event, "type", "")).lower():
        return False
    key = getattr(event, "key", None)
    if key != KEY_C and str(key).lower() != "c":
        return False
    action = getattr(event, "action", None)
    return action == 1 or str(action).lower() in ("press", "pressed", "1")


def main():
    TREE_MODEL.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE))
    ms.echo("Press C to set pos1, press C again to set pos2 and classify. \\killjob to stop.")

    pos1 = None
    with EventQueue() as events:
        events.register_key_listener()
        while True:
            event = events.get()
            if DEBUG:
                ms.echo(repr(event))
            if not is_c_press(event):
                continue

            point = get_point()
            if pos1 is None:
                pos1 = point
                ms.echo(f"pos1 = {pos1}")
            else:
                ms.echo(f"pos2 = {point}")
                try:
                    classify(pos1, point)
                except Exception as e:
                    ms.echo(f"Error: {e}")
                pos1 = None


main()