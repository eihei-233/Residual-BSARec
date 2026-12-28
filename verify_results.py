"""Verify the published aggregates and learning curves using the Python standard library."""
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent / "results" / "converged"
METRICS = [f"{name}@{k}" for k in (5, 10, 20) for name in ("HR", "NDCG")]
MODELS = set("GRU4Rec SASRec Residual Adaptive Global BSARec Attn Freq".split())


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def close(x, y):
    if not math.isclose(float(x), float(y), abs_tol=1e-10):
        raise ValueError(f"Mismatch: {x} vs {y}")


def main():
    runs = read_csv(BASE / "runs.csv")
    groups = defaultdict(dict)
    epochs = 0
    for row in runs:
        ds, seed, model = row["dataset"], int(row["seed"]), row["model"]
        p = BASE / ds / str(seed)
        result = json.loads((p / (model + ".json")).read_text())
        cfg = json.loads((p / "config.json").read_text())
        trace = read_csv(p / (model + "_dev.csv"))
        assert cfg["dataset"] == result["dataset"] == "BSA_" + ds
        assert cfg["seed"] == result["seed"] == seed and result["model"] == model
        assert cfg["patience"] == 10 and cfg["epochs"] == 200
        assert len(trace) == result["epochs_run"] == int(row["epochs_run"])
        best, selected = -1., 0
        for epoch, line in enumerate(trace, 1):
            value = float(line["NDCG@20"])
            assert int(line["epoch"]) == epoch and math.isfinite(float(line["loss"]))
            assert 0 <= value <= 1 and epoch - 1 - selected < cfg["patience"]
            if value > best:
                best, selected = value, epoch
            assert selected == int(line["best_epoch"])
        assert result["best_epoch"] == selected == int(row["best_epoch"])
        assert len(trace) - selected == cfg["patience"] and row["stop"] == "patience"
        close(best, result["dev_ndcg20"])
        for metric in METRICS:
            close(row[metric], result[metric])
        groups[ds, model][seed] = result
        epochs += len(trace)
    assert set(groups) == {(ds, m) for ds in ("Grocery", "ML1M") for m in MODELS}
    assert len(runs) == 48 and epochs == 2184
    summary = read_csv(BASE / "summary.csv")
    assert len(summary) == len(groups)
    for row in summary:
        group = groups[row["dataset"], row["model"]]
        assert set(group) == {42, 43, 44}
        for metric in METRICS:
            values = [r[metric] for r in group.values()]
            close(statistics.mean(values), row[metric+"_mean"])
            close(statistics.stdev(values), row[metric+"_std"])
    pairs = read_csv(BASE / "paired.csv")
    assert len(pairs) == 14
    for row in pairs:
        a, b = [groups[row["dataset"], m] for m in ("Residual", row["reference"])]
        diffs = [a[i]["NDCG@20"] - b[i]["NDCG@20"] for i in sorted(a)]
        close(statistics.mean(diffs), row["delta"])
        close(sum(d > 0 for d in diffs), row["wins"])
    print(f"PASS: {len(runs)} runs, {epochs} epochs, {len(summary)} summaries, {len(pairs)} paired comparisons")


if __name__ == "__main__":
    main()

