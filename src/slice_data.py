import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_TRAIN_PATH = ROOT_DIR / "data" / "source_data" / "train_transaction.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
HIDDEN_DIR = ROOT_DIR / "data" / "hidden"
RESULTS_DIR = ROOT_DIR / "results" / "data_splits"
SUMMARY_PATH = RESULTS_DIR / "splits_summary.json"
REPORT_PATH = RESULTS_DIR / "splits_summary.txt"

SEEDS = [0, 1, 2]
HELD_OUT_FRACTION = 0.20          # Latest 20% held out as future test set
LABELED_FRACTIONS = [0.01, 0.10]  # 1% and 10% ablation on the 80% historical pool
REQUIRED_COLS = {"TransactionID", "TransactionDT", "isFraud"}
WIDTH = 92


def create_splits() -> None:
    if not RAW_TRAIN_PATH.exists():
        raise FileNotFoundError(f"[FAIL] Missing raw dataset at: {RAW_TRAIN_PATH}")

    df = pd.read_csv(RAW_TRAIN_PATH)
    missing_cols = REQUIRED_COLS - set(df.columns)
    if missing_cols:
        raise ValueError(f"[FAIL] Raw CSV is missing required columns: {sorted(missing_cols)}")

    # 1. Entire Dataset Baseline (Before Split)
    total_rows = int(len(df))
    total_fraud = int(df["isFraud"].sum())
    total_fraud_rate = 100.0 * total_fraud / total_rows

    # 2. Time-Order Split (80% Historical Pool / 20% Held-Out Future Set)
    df = df.sort_values("TransactionDT", kind="mergesort").reset_index(drop=True)
    held_out_size = int(round(total_rows * HELD_OUT_FRACTION))
    held_out_df = df.iloc[-held_out_size:].reset_index(drop=True)
    pool_df = df.iloc[:-held_out_size].reset_index(drop=True)

    pool_max_dt = int(pool_df["TransactionDT"].max())
    held_out_min_dt = int(held_out_df["TransactionDT"].min())
    assert pool_max_dt <= held_out_min_dt, "Temporal leakage detected in time-order split."

    pool_fraud = int(pool_df["isFraud"].sum())
    pool_rate = 100.0 * pool_fraud / len(pool_df)

    # Save Held-Out Set (features public, labels hidden)
    held_out_X = held_out_df.drop(columns=["isFraud"])
    held_out_y = held_out_df[["TransactionID", "isFraud"]]
    assert "isFraud" not in held_out_X.columns, "Label leakage in held_out_X."

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    HIDDEN_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    held_out_X.to_csv(PROCESSED_DIR / "held_out_X.csv", index=False)
    held_out_y.to_csv(HIDDEN_DIR / "held_out_y.csv", index=False)

    held_out_fraud = int(held_out_y["isFraud"].sum())
    held_out_rate = 100.0 * held_out_fraud / len(held_out_y)

    if pool_df["isFraud"].nunique() < 2:
        raise ValueError("[FAIL] Historical pool must contain both fraud and non-fraud rows.")

    # 3. 1% and 10% Ablation Across 3 Seeds (Uses 100% of Historical Pool)
    ablation_summaries: dict[str, dict] = {}

    for frac in LABELED_FRACTIONS:
        pct_tag = f"pct_{int(round(frac * 100))}"
        seed_summaries: dict[str, dict] = {}

        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            sss = StratifiedShuffleSplit(
                n_splits=1,
                train_size=frac,
                random_state=seed,
            )
            labeled_idx, unlabeled_idx = next(sss.split(pool_df, pool_df["isFraud"]))
            assert len(set(labeled_idx).intersection(set(unlabeled_idx))) == 0, "Overlap between L and U."
            assert len(labeled_idx) + len(unlabeled_idx) == len(pool_df), "Unused rows in historical pool."

            labeled_idx = rng.permutation(labeled_idx)
            unlabeled_idx = rng.permutation(unlabeled_idx)

            labeled_set = pool_df.iloc[labeled_idx].reset_index(drop=True)
            unlabeled_full = pool_df.iloc[unlabeled_idx].reset_index(drop=True)

            # Compute fraud stats before stripping labels from unlabeled_set
            labeled_fraud = int(labeled_set["isFraud"].sum())
            labeled_rate = 100.0 * labeled_fraud / len(labeled_set)
            if labeled_fraud < 5:
                raise ValueError(f"[FAIL] {pct_tag} seed {seed} has too few fraud cases ({labeled_fraud}) for 5-fold CV.")

            unlabeled_fraud = int(unlabeled_full["isFraud"].sum())
            unlabeled_rate = 100.0 * unlabeled_fraud / len(unlabeled_full)

            unlabeled_set = unlabeled_full.drop(columns=["isFraud"])
            assert "isFraud" in labeled_set.columns, "Missing labels in labeled_set."
            assert "isFraud" not in unlabeled_set.columns, "Label leakage in unlabeled_set."

            seed_dir = PROCESSED_DIR / pct_tag / f"seed_{seed}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            labeled_set.to_csv(seed_dir / "labeled_set.csv", index=False)
            unlabeled_set.to_csv(seed_dir / "unlabeled_set.csv", index=False)

            seed_summaries[f"seed_{seed}"] = {
                "labeled_set_rows": len(labeled_set),
                "labeled_set_fraud": labeled_fraud,
                "labeled_set_fraud_pct": round(labeled_rate, 4),
                "unlabeled_set_rows": len(unlabeled_set),
                "unlabeled_set_fraud": unlabeled_fraud,
                "unlabeled_set_fraud_pct": round(unlabeled_rate, 4),
            }

        ablation_summaries[pct_tag] = seed_summaries

    summary = {
        "total_rows": total_rows,
        "total_fraud": total_fraud,
        "total_fraud_pct": round(total_fraud_rate, 4),
        "historical_pool_rows": len(pool_df),
        "historical_pool_fraud": pool_fraud,
        "historical_pool_fraud_pct": round(pool_rate, 4),
        "pool_max_dt": pool_max_dt,
        "held_out_min_dt": held_out_min_dt,
        "held_out_rows": len(held_out_X),
        "held_out_fraud": held_out_fraud,
        "held_out_fraud_pct": round(held_out_rate, 4),
        "target_metric": "PR-AUC",
        "ablations": ablation_summaries,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # 4. Write Human-Readable Text Report (Row Count + Fraud % for Every Dataset)
    lines: list[str] = [
        "=" * WIDTH,
        "DATA SPLITS & 3-SEED ABLATION SETUP (100% OF DATASET USED)",
        "=" * WIDTH,
        f"Source Dataset : {RAW_TRAIN_PATH.relative_to(ROOT_DIR)}",
        "Target Metric  : PR-AUC (locked for imbalanced fraud evaluation)",
        "",
        "-" * WIDTH,
        "1. TIME-ORDER SPLIT & CLASS BALANCE (80% HISTORICAL POOL / 20% HELD-OUT)",
        "   Sorted by TransactionDT so Held-Out Dataset contains only future rows",
        "-" * WIDTH,
        f"{'Dataset Partition':<28} | {'Rows':>12} | {'Fraud Cases':>14} | {'Fraud %':>10}",
        f"{'-'*28}-+-{'-'*12}-+-{'-'*14}-+-{'-'*10}",
        f"{'Entire Dataset (Raw)':<28} | {total_rows:>12,} | {total_fraud:>14,} | {total_fraud_rate:>9.2f}%",
        f"{'Historical Pool (80%)':<28} | {len(pool_df):>12,} | {pool_fraud:>14,} | {pool_rate:>9.2f}%",
        f"{'Held-Out Dataset (20%)':<28} | {len(held_out_X):>12,} | {held_out_fraud:>14,} | {held_out_rate:>9.2f}%",
        "-" * WIDTH,
        f"Temporal Guard : Pool max DT ({pool_max_dt}) <= Held-Out min DT ({held_out_min_dt})",
        f"Hidden Labels  : {HIDDEN_DIR.relative_to(ROOT_DIR)}/held_out_y.csv",
    ]

    for frac in LABELED_FRACTIONS:
        pct_num = int(round(frac * 100))
        pct_tag = f"pct_{pct_num}"
        lines.extend(
            [
                "",
                "-" * WIDTH,
                f"2. ABLATION ({pct_num}% LABELED / {100 - pct_num}% UNLABELED) ACROSS 3 SEEDS",
                "   Labeled Dataset = stratified sample | Unlabeled Dataset = remaining pool (labels stripped)",
                "-" * WIDTH,
                f"{'Seed':<8} | {'Labeled Rows':>12} | {'Labeled Fraud (%)':>19} | {'Unlabeled Rows':>14} | {'Unlabeled Fraud (%)':>21}",
                f"{'-'*8}-+-{'-'*12}-+-{'-'*19}-+-{'-'*14}-+-{'-'*21}",
            ]
        )
        for seed in SEEDS:
            s = ablation_summaries[pct_tag][f"seed_{seed}"]
            lab_str = f"{s['labeled_set_fraud']:,} ({s['labeled_set_fraud_pct']:.2f}%)"
            unlab_str = f"{s['unlabeled_set_fraud']:,} ({s['unlabeled_set_fraud_pct']:.2f}%)"
            lines.append(
                f"{f'seed_{seed}':<8} | {s['labeled_set_rows']:>12,} | {lab_str:>19} | "
                f"{s['unlabeled_set_rows']:>14,} | {unlab_str:>21}"
            )

    lines.extend(
        [
            "",
            "=" * WIDTH,
            "DATA SPLITS COMPLETE",
            "=" * WIDTH,
            f"JSON   : {SUMMARY_PATH.relative_to(ROOT_DIR)}",
            f"Report : {REPORT_PATH.relative_to(ROOT_DIR)}",
        ]
    )

    report_text = "\n".join(lines) + "\n"
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text, end="")


if __name__ == "__main__":
    create_splits()
