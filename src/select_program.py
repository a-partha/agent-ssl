import importlib.util
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
HIDDEN_DIR = ROOT_DIR / "data" / "hidden"

DATA_SEEDS = [0, 1, 2]
TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]
DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}
DEFAULT_LABEL_BUDGET = 25
DEFAULT_SELECTION_SEEDS = 10
BASE_SEED = 42
PRED_TIMEOUT_SEC = 180
WIDTH = 78


def parse_split_flag(argv: list[str], default: str = DEFAULT_SPLIT) -> str:
    if "--split" in argv:
        idx = argv.index("--split")
        if idx + 1 < len(argv):
            val = argv[idx + 1].strip()
            if val not in VALID_SPLITS:
                raise ValueError(f"--split must be one of {sorted(VALID_SPLITS)}, got '{val}'.")
            return val
    return default


def get_pool_dir(split_tag: str) -> Path:
    return ROOT_DIR / "candidate_pool" / split_tag


def get_pool_json_path(split_tag: str) -> Path:
    return get_pool_dir(split_tag) / "candidate_pool.json"


def get_results_dir(split_tag: str) -> Path:
    return ROOT_DIR / "results" / "program_selection" / split_tag


def get_selection_out_path(split_tag: str) -> Path:
    return get_results_dir(split_tag) / "program_selection.json"


def get_test_pred_path(split_tag: str, track: str, program_id: str) -> Path:
    return get_pool_dir(split_tag) / track / "test_preds" / f"{program_id}.npy"


def print_banner(title: str) -> None:
    line = "=" * WIDTH
    print(f"\n{line}\n  {title}\n{line}", flush=True)


def print_section(title: str, dataset_note: str, definitions: list[str] | None = None) -> None:
    line = "-" * WIDTH
    print(f"\n{line}\n  {title}\n  Dataset: {dataset_note}", flush=True)
    if definitions:
        for d in definitions:
            print(f"  {d}", flush=True)
    print(line, flush=True)


def parse_int_flag(argv: list[str], flag: str, default: int) -> int:
    if flag in argv:
        idx = argv.index(flag)
        if idx + 1 < len(argv):
            val = int(argv[idx + 1])
            if val <= 0:
                raise ValueError(f"{flag} must be a positive integer.")
            return val
    return default


def resolve_code_path(entry: dict, split_tag: str) -> Path:
    track_path = get_pool_dir(split_tag) / entry["track"] / "programs" / f"{entry['program_id']}.py"
    if track_path.exists():
        return track_path
    raw_path = Path(entry.get("code_path", ""))
    if raw_path.exists():
        return raw_path
    alt_root = ROOT_DIR / raw_path
    if alt_root.exists():
        return alt_root
    raise FileNotFoundError(f"Missing script for {entry['program_id']}: {track_path}")


def load_candidate_module(program_path: Path):
    spec = importlib.util.spec_from_file_location("candidate_program", str(program_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load program: {program_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "FraudAgent"):
        raise AttributeError(f"Missing class FraudAgent in {program_path}")
    return module


def validate_predictions(preds: np.ndarray, expected_len: int) -> np.ndarray:
    arr = np.asarray(preds, dtype=np.float64).ravel()
    if arr.shape[0] != expected_len:
        raise ValueError(f"Length mismatch: got {arr.shape[0]}, expected {expected_len}")
    if not np.isfinite(arr).all():
        raise ValueError("Predictions contain NaN or Inf")
    return np.clip(arr, 0.0, 1.0)


def run_worker_predict(
    program_path_str: str,
    track: str,
    out_npy_str: str,
    split_tag: str = DEFAULT_SPLIT,
) -> None:
    """Isolated worker: trains on Labeled Set (+ Unlabeled Set for AgentSSL)
    across 3 seeds and predicts on Held-Out Set features (hidden labels)."""
    held_out_X = pd.read_csv(PROCESSED_DIR / "held_out_X.csv")
    uses_unlabeled = track in {"AgentSSL_N", "AgentSSL_U"}
    module = load_candidate_module(Path(program_path_str))

    preds_by_seed: list[np.ndarray] = []
    for seed in DATA_SEEDS:
        seed_dir = PROCESSED_DIR / split_tag / f"seed_{seed}"
        labeled_df = pd.read_csv(seed_dir / "labeled_set.csv")
        unlabeled_arg = pd.read_csv(seed_dir / "unlabeled_set.csv") if uses_unlabeled else None

        agent = module.FraudAgent()
        agent.fit(labeled_df, unlabeled_arg)
        seed_preds = validate_predictions(agent.predict(held_out_X), len(held_out_X))
        preds_by_seed.append(seed_preds)

    out_path = Path(out_npy_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, np.vstack(preds_by_seed))


def generate_test_predictions(
    candidates: list[dict],
    expected_len: int,
    split_tag: str,
    recompute: bool = False,
) -> dict[str, np.ndarray]:
    print_section(
        f"PREPARATION: GENERATING HELD-OUT SET PREDICTIONS ({split_tag})",
        f"{split_tag} Labeled + Unlabeled (3 seeds) -> Held-Out Set ({expected_len:,} rows, hidden labels)",
    )
    preds_map: dict[str, np.ndarray] = {}
    total = len(candidates)
    cached_count = 0

    for idx, entry in enumerate(candidates, start=1):
        pid = entry["program_id"]
        track = entry["track"]
        pred_file = get_test_pred_path(split_tag, track, pid)
        pred_file.parent.mkdir(parents=True, exist_ok=True)

        if not recompute and pred_file.exists():
            arr = np.load(pred_file)
            if arr.shape == (len(DATA_SEEDS), expected_len) and np.isfinite(arr).all():
                preds_map[pid] = arr
                cached_count += 1
                continue

        try:
            code_path = resolve_code_path(entry, split_tag)
        except FileNotFoundError:
            print(
                f"  [{idx:>2}/{total}] {pid:<34} | {track:<10} | SKIP (missing script)",
                flush=True,
            )
            continue

        start = time.time()
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            str(code_path),
            track,
            str(pred_file),
            split_tag,
        ]
        try:
            res = subprocess.run(
                cmd,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                timeout=PRED_TIMEOUT_SEC,
            )
            elapsed = time.time() - start
            if res.returncode == 0 and pred_file.exists():
                arr = np.load(pred_file)
                if arr.shape == (len(DATA_SEEDS), expected_len) and np.isfinite(arr).all():
                    preds_map[pid] = arr
                    print(
                        f"  [{idx:>2}/{total}] {pid:<34} | {track:<10} | OK ({elapsed:>5.1f}s)",
                        flush=True,
                    )
                    continue
            print(
                f"  [{idx:>2}/{total}] {pid:<34} | {track:<10} | FAIL ({elapsed:>5.1f}s)",
                flush=True,
            )
        except subprocess.TimeoutExpired:
            print(
                f"  [{idx:>2}/{total}] {pid:<34} | {track:<10} | TIMEOUT (>{PRED_TIMEOUT_SEC}s)",
                flush=True,
            )

    if cached_count > 0:
        print(
            f"  [OK] Loaded {cached_count}/{total} cached test_preds from "
            f"candidate_pool/{split_tag}/<track>/test_preds/",
            flush=True,
        )
    print(
        f"  Ready for Program Selection: {len(preds_map)}/{total} candidate programs "
        "have valid Held-Out Set predictions.",
        flush=True,
    )
    return preds_map


def prepare_unsupervised_features(held_out_X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    num_cols = [
        c
        for c in held_out_X.select_dtypes(include=[np.number]).columns
        if c not in {"TransactionID", "TransactionDT", "isFraud"}
    ]
    if len(num_cols) == 0 or len(held_out_X) < 3:
        return np.array([], dtype=int), np.empty((0, 0), dtype=np.float64)

    n_samples = min(2000, len(held_out_X))
    sub_idx = np.random.RandomState(BASE_SEED).choice(
        len(held_out_X), size=n_samples, replace=False
    )
    X_sub = (
        held_out_X.iloc[sub_idx][num_cols]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0.0)
        .values
    )
    X_scaled = StandardScaler().fit_transform(X_sub)
    return sub_idx, X_scaled


def score_silhouette(probs: np.ndarray, sub_idx: np.ndarray, X_scaled: np.ndarray) -> float:
    if len(sub_idx) < 3:
        return 0.0
    p_sub = np.asarray(probs, dtype=np.float64).ravel()[sub_idx]
    if np.unique(p_sub).size < 2:
        return 0.0

    fraud_cutoff = float(np.quantile(p_sub, 0.95))
    cluster_labels = (p_sub >= fraud_cutoff).astype(int)
    if np.unique(cluster_labels).size < 2:
        cluster_labels = (p_sub > float(np.mean(p_sub))).astype(int)
    if np.unique(cluster_labels).size < 2:
        return 0.0

    sil = float(silhouette_score(X_scaled, cluster_labels))
    return float(np.clip((sil + 1.0) / 2.0, 0.0, 1.0))


def stratified_sample_indices(y: np.ndarray, budget: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    n_pos = int(round(budget * float(y.mean())))
    n_pos = max(1, min(n_pos, len(pos_idx), budget - 1))
    n_neg = min(budget - n_pos, len(neg_idx))

    chosen_pos = rng.choice(pos_idx, size=n_pos, replace=False)
    chosen_neg = rng.choice(neg_idx, size=n_neg, replace=False)
    selected = np.concatenate([chosen_pos, chosen_neg])
    rng.shuffle(selected)
    return selected


def compute_vote_disagreement(
    pool_ids: list[str],
    preds_map: dict[str, np.ndarray],
    top_quantile: float = 0.95,
) -> np.ndarray:
    """Computes scale-invariant vote entropy across candidate programs on the Held-Out Set."""
    mean_matrix = np.vstack([preds_map[pid].mean(axis=0) for pid in pool_ids])
    n_models, n_rows = mean_matrix.shape
    if n_models < 2:
        return np.ones(n_rows, dtype=np.float64)

    votes = np.zeros_like(mean_matrix, dtype=np.float64)
    for m in range(n_models):
        row_probs = mean_matrix[m]
        if np.unique(row_probs).size < 2:
            continue
        cutoff = float(np.quantile(row_probs, top_quantile))
        v = (row_probs >= cutoff).astype(np.float64)
        if v.sum() == n_rows:
            v = (row_probs > float(np.mean(row_probs))).astype(np.float64)
        votes[m] = v

    p_vote = votes.mean(axis=0)
    p_clip = np.clip(p_vote, 1e-12, 1.0 - 1e-12)
    vote_entropy = -(p_clip * np.log2(p_clip) + (1.0 - p_clip) * np.log2(1.0 - p_clip))
    vote_entropy = np.where((p_vote <= 0.0) | (p_vote >= 1.0), 0.0, vote_entropy)

    prob_var = np.var(mean_matrix, axis=0)
    max_var = float(prob_var.max())
    norm_var = prob_var / max_var if max_var > 1e-12 else np.zeros(n_rows, dtype=np.float64)

    disagreement = (vote_entropy ** 2) * (0.85 + 0.15 * norm_var)
    if float(disagreement.sum()) <= 1e-12:
        disagreement = norm_var
    return disagreement


def active_disagreement_sample(
    disagreement: np.ndarray,
    budget: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """ActiveTesting / VMA selection: samples top disagreement instances up to budget cutoff."""
    n_rows = len(disagreement)
    if float(disagreement.sum()) <= 1e-12:
        proposal = np.full(n_rows, 1.0 / n_rows, dtype=np.float64)
    else:
        proposal = 0.95 * (disagreement / disagreement.sum()) + 0.05 * (1.0 / n_rows)

    rng = np.random.RandomState(seed)
    remaining = np.ones(n_rows, dtype=bool)
    selected_indices: list[int] = []
    raw_weights: list[float] = []

    for _ in range(min(budget, n_rows)):
        rem_idx = np.where(remaining)[0]
        q_rem = proposal[rem_idx]
        q_rem = q_rem / q_rem.sum()

        pick_pos = int(rng.choice(len(rem_idx), p=q_rem))
        chosen_row = int(rem_idx[pick_pos])
        chosen_q = float(q_rem[pick_pos])

        weight = 1.0 / (len(rem_idx) * chosen_q)
        selected_indices.append(chosen_row)
        raw_weights.append(weight)
        remaining[chosen_row] = False

    weights = np.asarray(raw_weights, dtype=np.float64)
    min_w = float(np.min(weights))
    weights = np.clip(weights, min_w, min_w * 10.0)
    weights = weights / float(np.mean(weights))
    return np.asarray(selected_indices, dtype=int), weights


def compute_pr_auc_and_tiebreak(
    y_sub: np.ndarray,
    preds_3seed: np.ndarray,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float, str]:
    cal_scores: list[float] = []
    for s in range(preds_3seed.shape[0]):
        err = (preds_3seed[s] - y_sub) ** 2
        brier = (
            float(np.average(err, weights=sample_weight))
            if sample_weight is not None
            else float(np.mean(err))
        )
        cal_scores.append(1.0 - brier)
    cal_tiebreak = float(np.mean(cal_scores))

    if np.unique(y_sub).size < 2:
        return cal_tiebreak, cal_tiebreak, "1-Brier (1-class fallback)"

    pr_scores = [
        float(average_precision_score(y_sub, preds_3seed[s], sample_weight=sample_weight))
        for s in range(preds_3seed.shape[0])
    ]
    return float(np.mean(pr_scores)), cal_tiebreak, "PR-AUC"


def evaluate_multi_seed_pool(
    pool_entries: list[dict],
    preds_map: dict[str, np.ndarray],
    held_out_y: np.ndarray,
    sampler_fn,
    num_seeds: int,
    seed_offset: int,
) -> dict:
    pid_to_track = {e["program_id"]: e["track"] for e in pool_entries}
    pool_ids = [e["program_id"] for e in pool_entries]

    scores_by_pid: dict[str, list[float]] = {pid: [] for pid in pool_ids}
    cals_by_pid: dict[str, list[float]] = {pid: [] for pid in pool_ids}
    per_seed_records: list[dict] = []
    fraud_counts: list[int] = []
    metrics_seen: list[str] = []

    for s_idx in range(num_seeds):
        run_seed = seed_offset + s_idx
        sub_idx, sub_weights = sampler_fn(run_seed)
        y_sub = held_out_y[sub_idx]
        n_fraud = int(y_sub.sum())
        fraud_counts.append(n_fraud)

        tie_rng = np.random.RandomState(run_seed + 10000)
        seed_ranked: list[tuple[float, float, float, str]] = []
        seed_metric = "PR-AUC"

        for pid in pool_ids:
            sub_preds = preds_map[pid][:, sub_idx]
            score, cal, seed_metric = compute_pr_auc_and_tiebreak(
                y_sub, sub_preds, sample_weight=sub_weights
            )
            scores_by_pid[pid].append(score)
            cals_by_pid[pid].append(cal)
            seed_ranked.append((round(score, 9), round(cal, 9), float(tie_rng.random()), pid))

        metrics_seen.append(seed_metric)
        best_score, _, _, winner_pid = max(seed_ranked, key=lambda x: (x[0], x[1], x[2]))
        per_seed_records.append(
            {
                "selection_seed": run_seed,
                "program_id": winner_pid,
                "track": pid_to_track[winner_pid],
                "selection_score": round(float(best_score), 6),
                "fraud_caught": n_fraud,
                "selected_indices": sub_idx.tolist(),
            }
        )

    win_counts = Counter(r["program_id"] for r in per_seed_records)
    mean_scores = {pid: float(np.mean(scores_by_pid[pid])) for pid in pool_ids}
    sd_scores = {pid: float(np.std(scores_by_pid[pid])) for pid in pool_ids}
    mean_cals = {pid: float(np.mean(cals_by_pid[pid])) for pid in pool_ids}

    consensus_pid = max(
        pool_ids,
        key=lambda pid: (round(mean_scores[pid], 9), win_counts[pid], round(mean_cals[pid], 9)),
    )
    metric_label = "PR-AUC" if all(m == "PR-AUC" for m in metrics_seen) else "PR-AUC (with fallback)"

    return {
        "program_id": consensus_pid,
        "track": pid_to_track[consensus_pid],
        "selection_score": round(mean_scores[consensus_pid], 6),
        "selection_score_sd": round(sd_scores[consensus_pid], 6),
        "avg_revealed_fraud": round(float(np.mean(fraud_counts)), 2),
        "min_revealed_fraud": int(np.min(fraud_counts)),
        "max_revealed_fraud": int(np.max(fraud_counts)),
        "metric": metric_label,
        "per_seed_winners": per_seed_records,
        "all_mean_scores": {pid: round(mean_scores[pid], 6) for pid in pool_ids},
    }


def run_feedback_metric_selection(valid_entries: list[dict]) -> dict:
    print_section(
        "STRATEGY 1: FEEDBACK METRIC SELECTION (Search Winner)",
        "Program Search proxy scores (F) (Labeled Set k-fold CV / Unlabeled Set cluster math; Held-Out Set untouched)",
        [
            "Selected (As) = Program with the highest proxy score (F) during Program Search",
            "Proxy (F)     = Noisy validation PR-AUC (N tracks) or unsupervised metric (U tracks)",
        ],
    )
    by_track: dict[str, dict] = {}
    print(f"  {'Track':<12} | {'Feedback Metric':<25} | {'Selected (As)':<28} | {'Proxy (F)':>9}")
    print(f"  {'-' * 12}-+-{'-' * 25}-+-{'-' * 28}-+-{'-' * 9}")

    for track in TRACKS:
        track_entries = [e for e in valid_entries if e["track"] == track]
        if not track_entries:
            continue
        winner = max(track_entries, key=lambda e: float(e["proxy_score"]))
        by_track[track] = {
            "program_id": winner["program_id"],
            "track": track,
            "feedback_metric": winner["feedback_metric"],
            "selection_score": round(float(winner["proxy_score"]), 6),
        }
        print(
            f"  {track:<12} | {winner['feedback_metric']:<25} | "
            f"{winner['program_id']:<28} | {float(winner['proxy_score']):>9.4f}",
            flush=True,
        )

    noisy_entries = [e for e in valid_entries if e["feedback_metric"] == "noisy_validation_pr_auc"]
    unsup_entries = [e for e in valid_entries if e["feedback_metric"] == "unsupervised_metric"]

    overall_by_family: dict[str, dict] = {}
    if noisy_entries:
        w = max(noisy_entries, key=lambda e: float(e["proxy_score"]))
        overall_by_family["noisy_validation_pr_auc"] = {
            "program_id": w["program_id"],
            "track": w["track"],
            "selection_score": round(float(w["proxy_score"]), 6),
        }
    if unsup_entries:
        w = max(unsup_entries, key=lambda e: float(e["proxy_score"]))
        overall_by_family["unsupervised_metric"] = {
            "program_id": w["program_id"],
            "track": w["track"],
            "selection_score": round(float(w["proxy_score"]), 6),
        }

    print("-" * WIDTH)
    print("  Overall Winners by Feedback Scale (different scales are kept separate):")
    for fam, info in overall_by_family.items():
        print(
            f"    * {fam:<25} -> {info['program_id']} ({info['track']}) | "
            f"Proxy (F) = {info['selection_score']:.4f}",
            flush=True,
        )

    return {"by_track": by_track, "overall_by_feedback_family": overall_by_family}


def run_unsupervised_selection(
    valid_entries: list[dict],
    preds_map: dict[str, np.ndarray],
    held_out_X: pd.DataFrame,
) -> dict:
    print_section(
        "STRATEGY 2: UNSUPERVISED SELECTION (Label-Free Cluster Math)",
        f"Held-Out Set ({len(held_out_X):,} future transactions, all labels hidden)",
        [
            "Selected (As) = Program with the highest label-free cluster separation score",
            "Score         = 3-seed mean normalized Silhouette score in [0, 1] (not a PR-AUC score)",
        ],
    )
    sub_idx, X_scaled = prepare_unsupervised_features(held_out_X)
    all_scores: dict[str, float] = {}

    for entry in valid_entries:
        pid = entry["program_id"]
        preds_3seed = preds_map[pid]
        seed_sils = [score_silhouette(preds_3seed[s], sub_idx, X_scaled) for s in range(len(DATA_SEEDS))]
        all_scores[pid] = float(np.mean(seed_sils))

    by_track: dict[str, dict] = {}
    print(f"  {'Track':<12} | {'Metric':<25} | {'Selected (As)':<28} | {'Score':>7}")
    print(f"  {'-' * 12}-+-{'-' * 25}-+-{'-' * 28}-+-{'-' * 7}")

    for track in TRACKS:
        track_entries = [e for e in valid_entries if e["track"] == track]
        if not track_entries:
            continue
        best = max(track_entries, key=lambda e: all_scores[e["program_id"]])
        by_track[track] = {
            "program_id": best["program_id"],
            "track": track,
            "selection_score": round(all_scores[best["program_id"]], 6),
        }
        print(
            f"  {track:<12} | {'Silhouette (Held-Out)':<25} | "
            f"{best['program_id']:<28} | {all_scores[best['program_id']]:>7.4f}",
            flush=True,
        )

    overall_best = max(valid_entries, key=lambda e: all_scores[e["program_id"]])
    overall = {
        "program_id": overall_best["program_id"],
        "track": overall_best["track"],
        "selection_score": round(all_scores[overall_best["program_id"]], 6),
    }
    print("-" * WIDTH)
    print(
        f"  Overall Pool Winner ({len(valid_entries)} candidates): "
        f"{overall['program_id']} ({overall['track']}) | Score = {overall['selection_score']:.4f}",
        flush=True,
    )

    return {
        "metric": "silhouette_held_out",
        "by_track": by_track,
        "overall": overall,
        "all_scores": {k: round(v, 6) for k, v in all_scores.items()},
    }


def run_iid_selection(
    valid_entries: list[dict],
    preds_map: dict[str, np.ndarray],
    held_out_y: np.ndarray,
    label_budget: int,
    num_seeds: int,
) -> dict:
    print_section(
        f"STRATEGY 3: IID SELECTION (Stratified {label_budget}-Row Random Subset x {num_seeds} Seeds)",
        f"Held-Out Set ({label_budget}-row stratified random subset kept aside per seed; true labels revealed for subset only)",
        [
            f"PR-AUC       = Mean (+/-SD) score on the {label_budget}-row random subset across {num_seeds} seeds (higher is better)",
            f"Fraud Caught = Avg real fraud cases found in the {label_budget}-row random subset",
        ],
    )

    def iid_sampler(run_seed: int) -> tuple[np.ndarray, np.ndarray | None]:
        return stratified_sample_indices(held_out_y, label_budget, run_seed), None

    by_track: dict[str, dict] = {}
    print(
        f"  {'Track':<12} | {'Selected (As)':<28} | "
        f"{f'PR-AUC ({num_seeds} Seeds)':<18} | {'Fraud Caught':>12}"
    )
    print(f"  {'-' * 12}-+-{'-' * 28}-+-{'-' * 18}-+-{'-' * 12}")

    for track in TRACKS:
        track_entries = [e for e in valid_entries if e["track"] == track]
        if not track_entries:
            continue
        res = evaluate_multi_seed_pool(
            track_entries,
            preds_map,
            held_out_y,
            iid_sampler,
            num_seeds=num_seeds,
            seed_offset=BASE_SEED,
        )
        by_track[track] = res
        pr_col = f"{res['selection_score']:.4f} (+/-{res['selection_score_sd']:.4f})"
        frd_col = f"{res['avg_revealed_fraud']:>4.1f} / {label_budget}"
        print(
            f"  {track:<12} | {res['program_id']:<28} | {pr_col:<18} | {frd_col:>12}",
            flush=True,
        )

    overall = evaluate_multi_seed_pool(
        valid_entries,
        preds_map,
        held_out_y,
        iid_sampler,
        num_seeds=num_seeds,
        seed_offset=BASE_SEED,
    )
    print("-" * WIDTH)
    print(
        f"  Overall Pool Winner ({len(valid_entries)} candidates): "
        f"{overall['program_id']} ({overall['track']}) | "
        f"PR-AUC = {overall['selection_score']:.4f} (+/-{overall['selection_score_sd']:.4f}) | "
        f"Fraud Caught = {overall['avg_revealed_fraud']:.1f}/{label_budget}",
        flush=True,
    )

    return {
        "budget": label_budget,
        "num_selection_seeds": num_seeds,
        "by_track": by_track,
        "overall": overall,
    }


def run_active_selection(
    valid_entries: list[dict],
    preds_map: dict[str, np.ndarray],
    held_out_y: np.ndarray,
    label_budget: int,
    num_seeds: int,
) -> dict:
    print_section(
        f"STRATEGY 4: ACTIVE SELECTION (ActiveTesting / VMA, {label_budget}-Instance Cutoff x {num_seeds} Seeds)",
        f"Held-Out Set (all {len(held_out_y):,} predictions scanned -> scale-invariant vote entropy -> "
        f"top {label_budget} disagreement instances -> reveal true labels)",
        [
            f"PR-AUC       = Mean (+/-SD) reweighted score on the {label_budget}-instance cutoff across {num_seeds} seeds (higher is better)",
            f"Fraud Caught = Avg real fraud cases found in the {label_budget}-instance disagreement cutoff",
        ],
    )

    by_track: dict[str, dict] = {}
    print(
        f"  {'Track':<12} | {'Selected (As)':<28} | "
        f"{f'PR-AUC ({num_seeds} Seeds)':<18} | {'Fraud Caught':>12}"
    )
    print(f"  {'-' * 12}-+-{'-' * 28}-+-{'-' * 18}-+-{'-' * 12}")

    for t_idx, track in enumerate(TRACKS):
        track_entries = [e for e in valid_entries if e["track"] == track]
        if not track_entries:
            continue
        track_ids = [e["program_id"] for e in track_entries]
        track_disagreement = compute_vote_disagreement(track_ids, preds_map)

        def make_track_sampler(dis: np.ndarray):
            return lambda run_seed: active_disagreement_sample(dis, label_budget, run_seed)

        res = evaluate_multi_seed_pool(
            track_entries,
            preds_map,
            held_out_y,
            make_track_sampler(track_disagreement),
            num_seeds=num_seeds,
            seed_offset=BASE_SEED + 100 * (t_idx + 1),
        )
        by_track[track] = res
        pr_col = f"{res['selection_score']:.4f} (+/-{res['selection_score_sd']:.4f})"
        frd_col = f"{res['avg_revealed_fraud']:>4.1f} / {label_budget}"
        print(
            f"  {track:<12} | {res['program_id']:<28} | {pr_col:<18} | {frd_col:>12}",
            flush=True,
        )

    all_ids = [e["program_id"] for e in valid_entries]
    overall_disagreement = compute_vote_disagreement(all_ids, preds_map)
    contested_rows = int(np.sum(overall_disagreement > 0.0))

    overall = evaluate_multi_seed_pool(
        valid_entries,
        preds_map,
        held_out_y,
        lambda run_seed: active_disagreement_sample(overall_disagreement, label_budget, run_seed),
        num_seeds=num_seeds,
        seed_offset=BASE_SEED + 900,
    )
    print("-" * WIDTH)
    print(
        f"  Overall Pool Winner ({len(valid_entries)} candidates | {contested_rows:,}/{len(held_out_y):,} contested rows): "
        f"{overall['program_id']} ({overall['track']}) | "
        f"PR-AUC = {overall['selection_score']:.4f} (+/-{overall['selection_score_sd']:.4f}) | "
        f"Fraud Caught = {overall['avg_revealed_fraud']:.1f}/{label_budget}",
        flush=True,
    )

    return {
        "budget": label_budget,
        "num_selection_seeds": num_seeds,
        "contested_rows_overall": contested_rows,
        "by_track": by_track,
        "overall": overall,
    }


def print_final_summary(results: dict, split_tag: str) -> None:
    budget = results["label_budget"]
    n_seeds = results["num_selection_seeds"]
    selection_out_path = get_selection_out_path(split_tag)
    print_banner(f"PROGRAM SELECTION COMPLETE ({split_tag}): SELECTED PROGRAMS (As)")
    print(f"  {'Selection Strategy':<32} | {'Selected (As)':<28} | {'Track':<10}")
    print(f"  {'-' * 32}-+-{'-' * 28}-+-{'-' * 10}")

    fb = results["feedback_metric_selection"]["overall_by_feedback_family"]
    if "noisy_validation_pr_auc" in fb:
        w = fb["noisy_validation_pr_auc"]
        print(f"  {'Feedback Metric (Noisy Val)':<32} | {w['program_id']:<28} | {w['track']:<10}")
    if "unsupervised_metric" in fb:
        w = fb["unsupervised_metric"]
        print(f"  {'Feedback Metric (Unsup.)':<32} | {w['program_id']:<28} | {w['track']:<10}")

    u = results["unsupervised_selection"]["overall"]
    print(f"  {'Unsupervised Selection':<32} | {u['program_id']:<28} | {u['track']:<10}")

    iid = results["iid_selection"]["overall"]
    print(
        f"  {f'IID Selection ({budget} x {n_seeds} seeds)':<32} | "
        f"{iid['program_id']:<28} | {iid['track']:<10}"
    )

    act = results["active_selection"]["overall"]
    print(
        f"  {f'Active Selection ({budget} x {n_seeds} seeds)':<32} | "
        f"{act['program_id']:<28} | {act['track']:<10}"
    )

    print(f"  {'-' * 76}")
    print(f"  Selection decisions saved : {selection_out_path.relative_to(ROOT_DIR)}")
    print(f"  Cached test_preds         : candidate_pool/{split_tag}/<track>/test_preds/")
    print("  Test Oracle status        : UNTOUCHED (reserved for test_oracle.py)", flush=True)


def main() -> None:
    if len(sys.argv) >= 5 and sys.argv[1] == "--worker":
        split_arg = sys.argv[5] if len(sys.argv) >= 6 else DEFAULT_SPLIT
        run_worker_predict(sys.argv[2], sys.argv[3], sys.argv[4], split_arg)
        return

    split_tag = parse_split_flag(sys.argv)
    recompute = "--recompute" in sys.argv
    label_budget = parse_int_flag(sys.argv, "--budget", DEFAULT_LABEL_BUDGET)
    num_seeds = parse_int_flag(sys.argv, "--seeds", DEFAULT_SELECTION_SEEDS)

    pool_json_path = get_pool_json_path(split_tag)
    results_dir = get_results_dir(split_tag)
    selection_out_path = get_selection_out_path(split_tag)

    print_banner(f"PROGRAM SELECTION ({split_tag}: PICK WINNING PROGRAM As)")

    if not pool_json_path.exists():
        raise FileNotFoundError(
            f"[FAIL] Missing Candidate Pool: {pool_json_path}. Run src/agent_loop.py --split {split_tag} first."
        )
    held_out_x_path = PROCESSED_DIR / "held_out_X.csv"
    held_out_y_path = HIDDEN_DIR / "held_out_y.csv"
    if not held_out_x_path.exists() or not held_out_y_path.exists():
        raise FileNotFoundError("[FAIL] Missing Held-Out Set files. Run src/data_splits.py first.")

    candidates = json.loads(pool_json_path.read_text(encoding="utf-8"))
    if not candidates:
        raise RuntimeError(f"[FAIL] Candidate Pool is empty for {split_tag}. Run src/agent_loop.py --split {split_tag} first.")

    held_out_X = pd.read_csv(held_out_x_path)
    held_out_y = pd.read_csv(held_out_y_path)["isFraud"].to_numpy(dtype=int)

    print(f"  [OK] Active Data Split     : {split_tag}")
    print(f"  [OK] Candidate Pool loaded : {len(candidates)} programs across {len(TRACKS)} tracks")
    print(f"  [OK] Held-Out Set loaded   : {len(held_out_X):,} transactions (hidden labels)")
    print("  [OK] Target Metric         : PR-AUC")
    print(
        f"  [OK] Label Budget Cutoff   : {label_budget} labels/run across "
        f"{num_seeds} random seeds (IID & Active)"
    )

    preds_map = generate_test_predictions(candidates, len(held_out_X), split_tag=split_tag, recompute=recompute)
    valid_entries = [e for e in candidates if e["program_id"] in preds_map]
    if not valid_entries:
        raise RuntimeError("[FAIL] No candidate programs produced valid Held-Out Set predictions.")

    res_feedback = run_feedback_metric_selection(valid_entries)
    res_unsup = run_unsupervised_selection(valid_entries, preds_map, held_out_X)
    res_iid = run_iid_selection(valid_entries, preds_map, held_out_y, label_budget, num_seeds)
    res_active = run_active_selection(valid_entries, preds_map, held_out_y, label_budget, num_seeds)

    results = {
        "split": split_tag,
        "total_candidates_evaluated": len(valid_entries),
        "held_out_size": len(held_out_X),
        "label_budget": label_budget,
        "num_selection_seeds": num_seeds,
        "feedback_metric_selection": res_feedback,
        "unsupervised_selection": res_unsup,
        "iid_selection": res_iid,
        "active_selection": res_active,
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    selection_out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print_final_summary(results, split_tag)


if __name__ == "__main__":
    main()
