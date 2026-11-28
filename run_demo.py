"""End-to-end controlled-corruption demo on public Kepler light curves.

    python run_demo.py            # 5 model seeds, well under a minute on a laptop CPU
    python run_demo.py --seeds 1  # quicker smoke test

Steps
1. Load 25 Kepler Q1 long-cadence light curves from data/kepler_q1/.
2. Split by *star* into train / validation / test (no star appears in two splits).
3. Cut several windows from each star. Every window gives one original sample
   (label 0) and one deterministically corrupted copy (label 1) whose fault
   condition is assigned round-robin across the 12 conditions.
4. Every test window additionally receives all 12 conditions (the "stress grid"),
   so per-fault detection is measured on the same windows for every condition.
5. Train an SVM and a random forest on engineered features, and a small 1D CNN
   on a 2-channel time view. Decision thresholds are fixed on validation data
   before the test set is scored.
6. Report balanced accuracy, ROC AUC, false-alarm rate on original test windows
   and detection rate per fault condition; write tables and a figure to results/.
"""

from __future__ import annotations

import argparse
import sys
import time as clock
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from corruptions import CONDITIONS, FAMILIES, corrupt, stable_seed  # noqa: E402
from features import engineered_features, time_view  # noqa: E402
from models import cnn_scores, make_random_forest, make_svm, sklearn_scores, train_cnn  # noqa: E402
from plotting import plot_results  # noqa: E402

DATA_DIR = ROOT / "data" / "kepler_q1"
RESULTS_DIR = ROOT / "results"
KEPLER_LONG_CADENCE_DAYS = 29.4244 / (60 * 24)
WINDOWS_PER_STAR = 16
WINDOW_DAYS = (10.0, 22.0)
N_TEST_STARS, N_VAL_STARS = 6, 4
DATA_SEED = 42
FAMILY_LABELS = {
    "random_data_loss": "Random data loss",
    "structured_coverage_loss": "Structured coverage loss",
    "calibration_error": "Calibration error",
    "contamination": "Contamination",
}


# ----------------------------------------------------------------------------- data
def load_stars() -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    stars = {}
    for path in sorted(DATA_DIR.glob("kic_*_q1_long.csv")):
        kic = int(path.name.split("_")[1])
        frame = pd.read_csv(path).dropna().sort_values("Time (days)")
        stars[kic] = (
            frame["Time (days)"].to_numpy(np.float64),
            frame["Flux"].to_numpy(np.float64),
            frame["Flux Error"].to_numpy(np.float64),
        )
    if not stars:
        raise SystemExit(f"No light curves found in {DATA_DIR}")
    return stars


def split_stars(kics: list[int]) -> dict[str, list[int]]:
    order = np.random.default_rng(DATA_SEED).permutation(sorted(kics)).tolist()
    return {
        "test": order[:N_TEST_STARS],
        "val": order[N_TEST_STARS:N_TEST_STARS + N_VAL_STARS],
        "train": order[N_TEST_STARS + N_VAL_STARS:],
    }


def windows_for_star(kic: int, curve) -> list[tuple[str, tuple[np.ndarray, ...]]]:
    t, f, e = curve
    out = []
    for w in range(WINDOWS_PER_STAR):
        rng = np.random.default_rng(stable_seed(kic, w, "window", base=DATA_SEED))
        duration = rng.uniform(*WINDOW_DAYS)
        start = rng.uniform(t[0], t[-1] - duration)
        keep = (t >= start) & (t <= start + duration)
        out.append((f"{kic}-w{w}", (t[keep], f[keep], e[keep])))
    return out


def make_record(window_id, kic, split, kind, family, severity, curve) -> dict:
    t, f, e = curve
    return {
        "window_id": window_id,
        "kic": kic,
        "split": split,
        "set": kind,  # "balanced" or "grid"
        "label": 0 if family == "original" else 1,
        "family": family,
        "severity": severity,
        "features": engineered_features(t, f, e),
        "view": time_view(t, f, KEPLER_LONG_CADENCE_DAYS),
    }


def build_samples(stars, splits) -> pd.DataFrame:
    rows = []
    for split, kics in splits.items():
        position = 0
        for kic in kics:
            for window_id, curve in windows_for_star(kic, stars[kic]):
                rows.append(make_record(window_id, kic, split, "balanced", "original", 0.0, curve))
                family, severity = CONDITIONS[position % len(CONDITIONS)]
                position += 1
                seed = stable_seed(window_id, family, severity, base=DATA_SEED)
                rows.append(make_record(window_id, kic, split, "balanced", family, severity,
                                        corrupt(*curve, family, severity, seed)))
                if split == "test":
                    for g_family, g_severity in CONDITIONS:
                        seed = stable_seed(window_id, g_family, g_severity, base=DATA_SEED)
                        rows.append(make_record(window_id, kic, split, "grid", g_family, g_severity,
                                                corrupt(*curve, g_family, g_severity, seed)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- evaluation
def fixed_threshold(y: np.ndarray, score: np.ndarray, default: float) -> float:
    """Validation threshold maximising balanced accuracy (ties -> closest to default)."""

    values = np.unique(score)
    candidates = np.concatenate([[values[0] - 1e-9], (values[:-1] + values[1:]) / 2, [values[-1] + 1e-9]])
    ba = np.array([balanced_accuracy_score(y, (score >= c).astype(int)) for c in candidates])
    best = candidates[np.isclose(ba, ba.max())]
    return float(best[np.argmin(np.abs(best - default))])


def evaluate(name, seed, threshold, test_bal, s_bal, test_grid, s_grid) -> tuple[dict, list[dict]]:
    y = test_bal["label"].to_numpy()
    flagged = (s_bal >= threshold).astype(int)
    originals = y == 0
    summary = {
        "model": name,
        "seed": seed,
        "balanced_accuracy": balanced_accuracy_score(y, flagged),
        "roc_auc": roc_auc_score(y, s_bal),
        "false_alarm_rate": flagged[originals].mean(),
        "grid_detection_rate": (s_grid >= threshold).mean(),
    }
    per_condition = []
    grid_flag = s_grid >= threshold
    for family, severity in CONDITIONS:
        mask = ((test_grid["family"] == family) & (test_grid["severity"] == severity)).to_numpy()
        per_condition.append({"model": name, "seed": seed, "family": family, "severity": severity,
                              "detection_rate": grid_flag[mask].mean()})
    return summary, per_condition


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5, help="number of model seeds (default 5)")
    parser.add_argument("--epochs", type=int, default=40, help="CNN training epochs (default 40)")
    args = parser.parse_args()
    started = clock.perf_counter()

    stars = load_stars()
    splits = split_stars(list(stars))
    samples = build_samples(stars, splits)
    train = samples[(samples.split == "train")]
    val = samples[(samples.split == "val")]
    test_bal = samples[(samples.split == "test") & (samples.set == "balanced")]
    test_grid = samples[(samples.split == "test") & (samples.set == "grid")]
    print(f"Stars: {len(stars)}  (train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])})")
    print(f"Samples: train {len(train)}, val {len(val)}, test balanced {len(test_bal)} "
          f"({int((test_bal.label == 0).sum())} originals), test stress grid {len(test_grid)}")

    def stack(frame, column):
        return np.stack(frame[column].to_list())

    Xf = {k: stack(v, "features") for k, v in {"train": train, "val": val, "bal": test_bal, "grid": test_grid}.items()}
    Xv = {k: stack(v, "view") for k, v in {"train": train, "val": val, "bal": test_bal, "grid": test_grid}.items()}
    y_train, y_val = train["label"].to_numpy(), val["label"].to_numpy()

    summaries, conditions = [], []
    for seed in range(args.seeds):
        for name, factory, default in (("SVM", make_svm, 0.0), ("Random forest", make_random_forest, 0.5)):
            model = factory(seed).fit(Xf["train"], y_train)
            thr = fixed_threshold(y_val, sklearn_scores(model, Xf["val"]), default)
            s, c = evaluate(name, seed, thr, test_bal, sklearn_scores(model, Xf["bal"]),
                            test_grid, sklearn_scores(model, Xf["grid"]))
            summaries.append(s)
            conditions += c
        cnn = train_cnn(Xv["train"], y_train, Xv["val"], y_val, seed=seed, epochs=args.epochs)
        thr = fixed_threshold(y_val, cnn_scores(cnn, Xv["val"]), 0.5)
        s, c = evaluate("1D CNN", seed, thr, test_bal, cnn_scores(cnn, Xv["bal"]),
                        test_grid, cnn_scores(cnn, Xv["grid"]))
        summaries.append(s)
        conditions += c
        print(f"  seed {seed} done ({clock.perf_counter() - started:.0f}s)")

    RESULTS_DIR.mkdir(exist_ok=True)
    order = ["SVM", "1D CNN", "Random forest"]
    per_seed = pd.DataFrame(summaries)
    per_cond = pd.DataFrame(conditions)
    per_seed.to_csv(RESULTS_DIR / "summary_per_seed.csv", index=False, float_format="%.4f")
    per_cond.to_csv(RESULTS_DIR / "per_condition_per_seed.csv", index=False, float_format="%.4f")

    metrics = ["balanced_accuracy", "roc_auc", "grid_detection_rate", "false_alarm_rate"]
    summary = per_seed.groupby("model")[metrics].agg(["mean", "std"]).reindex(order)
    family_table = (per_cond.groupby(["model", "family"])["detection_rate"].mean().unstack()
                    .reindex(index=order, columns=list(FAMILIES)))
    condition_table = (per_cond.groupby(["model", "family", "severity"])["detection_rate"].mean()
                       .unstack("model")[order].reindex(pd.MultiIndex.from_tuples(CONDITIONS)))

    write_markdown(summary, family_table, condition_table, splits, train, val, test_bal, test_grid, args)
    plot_results(per_cond, per_seed, order, FAMILY_LABELS, RESULTS_DIR / "detection_vs_false_alarms.png")

    print("\nHeadline (mean over seeds, test stars never seen in training):")
    for model in order:
        row = summary.loc[model]
        print(f"  {model:<14} balanced acc {row[('balanced_accuracy', 'mean')]:.3f}  "
              f"ROC AUC {row[('roc_auc', 'mean')]:.3f}  "
              f"detection (grid) {row[('grid_detection_rate', 'mean')]:.3f}  "
              f"false alarms on originals {row[('false_alarm_rate', 'mean')]:.3f}")
    print("\nDetection rate by fault family (mean over severities and seeds):")
    print(family_table.rename(columns=FAMILY_LABELS).round(3).to_string())
    print(f"\nWrote results/ in {clock.perf_counter() - started:.0f}s")


def write_markdown(summary, family_table, condition_table, splits, train, val, test_bal, test_grid, args) -> None:
    def fmt(model, metric):
        return f"{summary.loc[model, (metric, 'mean')]:.3f} ± {summary.loc[model, (metric, 'std')]:.3f}"

    lines = [
        "# Demo results",
        "",
        f"Generated by `python run_demo.py --seeds {args.seeds}`. Mean ± std over {args.seeds} model seed(s); "
        f"data seed {DATA_SEED}.",
        "",
        f"- Stars: train {len(splits['train'])}, validation {len(splits['val'])}, test {len(splits['test'])} "
        "(split by star)",
        f"- Samples: train {len(train)}, validation {len(val)}, balanced test {len(test_bal)} "
        f"({int((test_bal.label == 0).sum())} original windows), stress grid {len(test_grid)} corrupted copies",
        "",
        "## Summary",
        "",
        "| Model | Balanced accuracy | ROC AUC | Detection (stress grid) | False-alarm rate on originals |",
        "|---|---|---|---|---|",
    ]
    for model in summary.index:
        lines.append(f"| {model} | {fmt(model, 'balanced_accuracy')} | {fmt(model, 'roc_auc')} | "
                     f"{fmt(model, 'grid_detection_rate')} | {fmt(model, 'false_alarm_rate')} |")
    lines += ["", "## Detection rate by fault family (mean over severities)", "",
              "| Model | " + " | ".join(FAMILY_LABELS[f] for f in family_table.columns) + " |",
              "|---" * (len(family_table.columns) + 1) + "|"]
    for model, row in family_table.iterrows():
        lines.append(f"| {model} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    lines += ["", "## Detection rate by condition", "",
              "| Fault | Severity | " + " | ".join(condition_table.columns) + " |",
              "|---|---" + "|---" * len(condition_table.columns) + "|"]
    for (family, severity), row in condition_table.iterrows():
        lines.append(f"| {FAMILY_LABELS[family]} | {severity:.1f} | " + " | ".join(f"{v:.3f}" for v in row) + " |")
    (RESULTS_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
