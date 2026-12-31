import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

SEEDS = [0, 1, 2]
TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]
DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}


def parse_split_flag(argv: list[str], default: str = DEFAULT_SPLIT) -> str:
    if "--split" in argv:
        idx = argv.index("--split")
        if idx + 1 < len(argv):
            val = argv[idx + 1].strip()
            if val not in VALID_SPLITS:
                raise ValueError(f"--split must be one of {sorted(VALID_SPLITS)}, got '{val}'.")
            return val
    return default


def get_feedback_metric_name(track: str) -> str:
    if track in {"AgentSL_N", "AgentSSL_N"}:
        return "noisy_validation_pr_auc"
    if track in {"AgentSL_U", "AgentSSL_U"}:
        return "unsupervised_metric"
    raise ValueError(f"Unsupported track: {track}")


def load_candidate_module(program_path: str):
    spec = importlib.util.spec_from_file_location("candidate_program", program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load program: {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "FraudAgent"):
        raise AttributeError("Candidate program is missing class FraudAgent")
    return module


def validate_predictions(preds: np.ndarray, expected_len: int, label_name: str) -> np.ndarray:
    arr = np.asarray(preds, dtype=np.float64).ravel()
    if arr.shape[0] != expected_len:
        raise ValueError(
            f"{label_name} length mismatch: got {arr.shape[0]}, expected {expected_len}"
        )
    if not np.isfinite(arr).all():
        raise ValueError(f"{label_name} contains NaN or Inf")
    return np.clip(arr, 0.0, 1.0)


def compute_unsupervised_metric(probs: np.ndarray, X_eval: pd.DataFrame) -> float:
    num_cols = [
        c
        for c in X_eval.select_dtypes(include=[np.number]).columns
        if c not in {"TransactionID", "TransactionDT", "isFraud"}
    ]
    if len(num_cols) == 0 or len(X_eval) < 3:
        return 0.0

    n_samples = min(2000, len(X_eval))
    sub_idx = np.random.RandomState(42).choice(len(X_eval), size=n_samples, replace=False)
    X_sub = (
        X_eval.iloc[sub_idx][num_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )
    p_sub = np.asarray(probs, dtype=np.float64).ravel()[sub_idx]

    if np.unique(p_sub).size < 2:
        return 0.0

    fraud_cutoff = float(np.quantile(p_sub, 0.95))
    cluster_labels = (p_sub >= fraud_cutoff).astype(int)
    if np.unique(cluster_labels).size < 2:
        cluster_labels = (p_sub > float(np.mean(p_sub))).astype(int)
    if np.unique(cluster_labels).size < 2:
        return 0.0

    X_scaled = StandardScaler().fit_transform(X_sub)
    sil = float(silhouette_score(X_scaled, cluster_labels))
    return float(np.clip((sil + 1.0) / 2.0, 0.0, 1.0))


def evaluate_seed(module, seed: int, track: str, metric_name: str, split_tag: str) -> dict:
    seed_dir = PROCESSED_DIR / split_tag / f"seed_{seed}"
    labeled_df = pd.read_csv(seed_dir / "labeled_set.csv")
    unlabeled_df = pd.read_csv(seed_dir / "unlabeled_set.csv")

    uses_unlabeled_data = track in {"AgentSSL_N", "AgentSSL_U"}
    uses_noisy_val_feedback = metric_name == "noisy_validation_pr_auc"
    unlabeled_arg = unlabeled_df if uses_unlabeled_data else None

    y_labeled = labeled_df["isFraud"].to_numpy(dtype=int)
    X_labeled = labeled_df.drop(columns=["isFraud"])

    if uses_noisy_val_feedback:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof_preds = np.zeros(len(labeled_df), dtype=np.float64)
        for train_idx, val_idx in skf.split(X_labeled, y_labeled):
            fold_labeled = labeled_df.iloc[train_idx].reset_index(drop=True)
            fold_val_X = X_labeled.iloc[val_idx].reset_index(drop=True)

            agent = module.FraudAgent()
            agent.fit(fold_labeled, unlabeled_arg)

            fold_preds = validate_predictions(
                agent.predict(fold_val_X), len(fold_val_X), "fold_val_preds"
            )
            oof_preds[val_idx] = fold_preds
        proxy_score = float(average_precision_score(y_labeled, oof_preds))
    else:
        agent = module.FraudAgent()
        agent.fit(labeled_df, unlabeled_arg)
        unlabeled_preds = validate_predictions(
            agent.predict(unlabeled_df), len(unlabeled_df), "unlabeled_preds"
        )
        proxy_score = compute_unsupervised_metric(unlabeled_preds, unlabeled_df)

    return {
        "seed": seed,
        "feedback_metric": metric_name,
        "proxy_score": proxy_score,
    }


def evaluate_program(
    program_path: str,
    track: str,
    meta_out_path: str,
    split_tag: str = DEFAULT_SPLIT,
) -> None:
    metric_name = get_feedback_metric_name(track)
    module = load_candidate_module(program_path)

    per_seed = [evaluate_seed(module, seed, track, metric_name, split_tag) for seed in SEEDS]
    proxy_score = float(np.mean([r["proxy_score"] for r in per_seed]))

    result = {
        "program_path": program_path,
        "split": split_tag,
        "track": track,
        "seeds": SEEDS,
        "feedback_metric": metric_name,
        "proxy_score": proxy_score,
        "per_seed": per_seed,
    }

    meta_path = Path(meta_out_path)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    seed_scores = ", ".join(f"{r['proxy_score']:.4f}" for r in per_seed)
    print(f"[{split_tag}] {metric_name}={proxy_score:.4f} (seeds: {seed_scores})", flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 4:
        print("Usage: python src/evaluate.py <program_path> <track> <meta_out_path> [--split pct_1|pct_10]")
        sys.exit(1)
    split_tag = parse_split_flag(sys.argv[4:])
    evaluate_program(sys.argv[1], sys.argv[2], sys.argv[3], split_tag=split_tag)
