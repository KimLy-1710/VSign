"""Phân tích các lần chạy trong runs/: val tách theo nguồn, test theo từng người, các cặp ký hiệu hay nhầm.

Dùng lại đúng cách chia tập của train.py (make_splits, cùng seed), nên phải chạy trên cùng dữ liệu đã train.

Cách dùng:
    python analyze_runs.py        # mọi lần chạy trong runs/
    python analyze_runs.py 6      # 6 lần chạy mới nhất
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import argparse
import collections
import json
from pathlib import Path

import numpy as np

import dataio
import features as ft
import train as T

ROOT = Path(__file__).resolve().parent


def group(s: dict) -> str:
    return "visl" if s["source"] == "visl" else f"{s['signer']}_s{s['session']}"


def by_group(idx, pred, y, samples) -> dict[str, str]:
    acc = collections.defaultdict(list)
    for i, p in zip(idx, pred):
        acc[group(samples[i])].append(p == y[i])
    return {k: f"{np.mean(v):.1%} (n={len(v)})" for k, v in sorted(acc.items())}


def main() -> int:
    p = argparse.ArgumentParser(description="Phân tích các lần chạy trong runs/.")
    p.add_argument("last", nargs="?", type=int, default=0, help="chỉ lấy N lần chạy mới nhất (0 = tất cả)")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--labels", default=str(ROOT / "labels.json"))
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top", type=int, default=12, help="số cặp nhầm lẫn in ra")
    a = p.parse_args()

    import keras

    labels = dataio.load_labels(Path(a.labels))
    names = [l["slug"] for l in labels]
    samples = T.load_samples(Path(a.data_dir), labels)
    tr, va, te, src = T.make_splits(samples, a.val_frac, a.seed)
    x_norm = np.stack([ft.normalize(s["x"]) for s in samples])
    y = np.array([s["y"] for s in samples])
    print(f"{len(samples)} mẫu: train {len(tr)}, val {len(va)}, test {len(te)} ({src})")
    print("val gồm:", dict(collections.Counter(group(samples[i]) for i in va)))

    runs = sorted(r for r in Path(a.runs_dir).iterdir() if (r / "model.keras").exists() and (r / "config.json").exists())
    for run in runs[-a.last:] if a.last else runs:
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        model = keras.models.load_model(run / "model.keras")
        sel = lambda idx: np.stack([ft.select(x, cfg["features"]) for x in x_norm[idx]])
        pv = model.predict(sel(va), verbose=0).argmax(1)
        pt = model.predict(sel(te), verbose=0).argmax(1)
        conf = collections.Counter((names[y[i]], names[q]) for i, q in zip(te, pt) if q != y[i])
        print(f"\n## {run.name}")
        print("  val theo nguồn:", by_group(va, pv, y, samples))
        print(f"  test {np.mean(pt == y[te]):.1%} | theo người:", by_group(te, pt, y, samples))
        print("  nhầm (thật→đoán ×n):", ", ".join(f"{t}→{q}×{n}" for (t, q), n in conf.most_common(a.top)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
