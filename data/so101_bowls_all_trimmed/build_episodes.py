import argparse
import csv
import json
from pathlib import Path

import pyarrow.parquet as pq

COLUMNS = [
    "episode_index", "task", "length", "layout", "layout_label", "blue_x", "blue_y", "pink_x", "pink_y",
    "layout_split", "index_split", "quarter_seed0",
]


def load_ids(path, key):
    return set(json.loads(Path(path).read_text())[key])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-csv", required=True)
    ap.add_argument("--hub-episodes", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    here = Path(__file__).resolve().parent
    layout = json.loads((here / "split_layout_157_25.json").read_text())
    layout_val = set(layout["val_episodes"])
    layout_train = set(layout["train_episodes"])
    heldout10 = load_ids(here / "split_index_heldout10.json", "episodes")
    train172 = load_ids(here / "split_index_172_10.json", "episodes")
    quarter = load_ids(here / "split_quarter_seed0.json", "episodes")
    hub = {r["episode_index"]: r for r in pq.read_table(a.hub_episodes).to_pylist()}
    with open(a.index_csv, newline="") as f:
        meta = {int(r["episode"]): r for r in csv.DictReader(f)}
    assert sorted(hub) == sorted(meta) == list(range(182))
    rows = []
    for e in range(182):
        m = meta[e]
        h = hub[e]
        assert h["tasks"][0] == m["task"]
        rows.append({
            "episode_index": e,
            "task": h["tasks"][0],
            "length": h["length"],
            "layout": m["layout"],
            "layout_label": m["layout_label"],
            "blue_x": m["blue_x"], "blue_y": m["blue_y"], "pink_x": m["pink_x"], "pink_y": m["pink_y"],
            "layout_split": "val" if e in layout_val else "train" if e in layout_train else "none",
            "index_split": "heldout" if e in heldout10 else "train" if e in train172 else "none",
            "quarter_seed0": "yes" if e in quarter else "no",
        })
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
