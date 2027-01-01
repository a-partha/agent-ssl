from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]


def is_warm_start_id(program_id: str) -> bool:
    normalized = str(program_id).lower().replace("_", "").replace("-", "")
    return "warmstart" in normalized


def strip_baseline_suffix(label: str) -> str:
    return re.sub(r"\s*\(baseline\)\s*$", "", str(label).strip(), flags=re.IGNORECASE).strip()


def get_agent_type(track: str) -> str:
    return "AgentSSL" if str(track).startswith("AgentSSL") else "AgentSL"


def get_feedback_type(feedback_metric: str = "", track: str = "") -> str:
    fm = str(feedback_metric).strip().lower()
    tr = str(track).strip()
    if fm == "noisy_validation_pr_auc" or tr.endswith("_N"):
        return "Noisy Validation"
    if fm == "unsupervised_metric" or tr.endswith("_U"):
        return "Unsupervised Metrics"
    return str(feedback_metric).strip() or "Unknown Feedback"


def format_model_option(method_label: str, track: str, feedback_metric: str = "") -> str:
    return f"{method_label} ({get_agent_type(track)}) · {get_feedback_type(feedback_metric, track)}"


def safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return round(f, 6) if np.isfinite(f) else None


def safe_pearson(xs: np.ndarray, ys: np.ndarray) -> float | None:
    if len(xs) < 3 or float(np.std(xs)) <= 1e-12 or float(np.std(ys)) <= 1e-12:
        return None
    val = float(np.corrcoef(xs, ys)[0, 1])
    return val if np.isfinite(val) else None


def format_search_guide(raw_qual: str | None, r_val: float | None) -> str:
    text = (raw_qual or "").strip().lower()
    if "mislead" in text:
        return "Misleading Search Guide"
    if "unreliable" in text or "random" in text:
        return "Unreliable Search Guide"
    if "partial" in text or "weak" in text or "moderate" in text:
        return "Partial Search Guide"
    if "reliable" in text or "strong" in text:
        return "Reliable Search Guide"
    if r_val is None:
        return "Search Guide"
    if r_val >= 0.7:
        return "Reliable Search Guide"
    if r_val >= 0.3:
        return "Partial Search Guide"
    if r_val <= -0.3:
        return "Misleading Search Guide"
    return "Unreliable Search Guide"


def resolve_first_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def discover_available_splits(base_dir: Path) -> list[str]:
    found: list[str] = []
    root = base_dir / "results" / "test_oracle"
    for sub in sorted(root.iterdir()) if root.is_dir() else []:
        if not sub.is_dir():
            continue
        split = sub.name
        oracle_cand = resolve_first_existing([sub / f"oracle_scores_{split}.csv", sub / "oracle_scores.csv"])
        if oracle_cand is not None:
            found.append(split)

    def _split_sort_key(tag: str) -> tuple[int, str]:
        m = re.fullmatch(r"pct_(\d+)", tag)
        return (int(m.group(1)), tag) if m else (10**9, tag)

    return sorted(found, key=_split_sort_key) if found else ["pct_1"]


def parse_split_ratio(split_tag: str) -> float | None:
    m = re.fullmatch(r"pct_(\d+(?:\.\d+)?)", str(split_tag).strip())
    return float(m.group(1)) / 100.0 if m else None


def load_splits_summary(base_dir: Path, split_tag: str) -> dict[str, Any]:
    splits_path = resolve_first_existing(
        [
            base_dir / "results" / "data_splits" / f"splits_summary_{split_tag}.json",
            base_dir / "results" / "data_splits" / "splits_summary.json",
            base_dir / "splits_summary.json",
        ]
    )
    if splits_path is None:
        return {}
    raw = splits_path.read_text(encoding="utf-8-sig").strip()
    return json.loads(raw) if raw else {}


def build_split_label(split_tag: str, summary: dict[str, Any]) -> str:
    split_block = summary.get("splits", {}).get(split_tag, summary)
    seed_0 = split_block.get("seeds", {}).get("seed_0", {})
    labeled_n = seed_0.get("labeled_set_rows") or split_block.get("labeled_set_rows")
    ratio = parse_split_ratio(split_tag)
    pct_str = f"{ratio * 100:g}%" if ratio is not None else split_tag
    if labeled_n is not None:
        return f"{pct_str} ({int(labeled_n):,} labels)"
    return f"{pct_str} labeled split"


def resolve_pred_path(base_dir: Path, split_tag: str, program_id: str, track: str) -> Path | None:
    return resolve_first_existing(
        [
            base_dir / "candidate_pool" / split_tag / track / "test_preds" / f"{program_id}.npy",
            base_dir / "candidate_pool" / track / "test_preds" / f"{program_id}.npy",
            base_dir / "candidate_pool" / "held_out_preds" / f"{program_id}.npy",
            base_dir / "candidate_pool" / "test_preds" / f"{program_id}.npy",
            base_dir / "candidate_pool" / f"{program_id}.npy",
        ]
    )


def compute_alert_curve(scores: np.ndarray, y_true: np.ndarray, capacities_pct: list[int]) -> list[dict[str, Any]]:
    n_rows = len(y_true)
    total_fraud = int(y_true.sum())
    order = np.argsort(-scores, kind="mergesort")
    cum_fraud = np.cumsum(y_true[order])

    records: list[dict[str, Any]] = []
    for pct in capacities_pct:
        k = max(1, int(round((pct / 100.0) * n_rows)))
        caught = int(cum_fraud[k - 1])
        records.append(
            {
                "capacity_pct": pct,
                "flagged_rows": k,
                "fraud_caught": caught,
                "true_fraud_pct": round((100.0 * caught / k) if k > 0 else 0.0, 2),
                "fraud_recall_pct": round((100.0 * caught / total_fraud) if total_fraud > 0 else 0.0, 2),
            }
        )
    return records


def compute_best_precision_at_1(
    preds_map: dict[str, np.ndarray], held_out_y: np.ndarray, oracle_df: pd.DataFrame
) -> tuple[float | None, str]:
    if not preds_map or len(held_out_y) == 0:
        return None, ""
    track_lookup = {str(r["program_id"]): str(r["track"]) for _, r in oracle_df.iterrows()}
    best_prec: float | None = None
    best_agent = ""
    for pid, arr in preds_map.items():
        curve = compute_alert_curve(arr.mean(axis=0), held_out_y, [1])
        prec = float(curve[0]["true_fraud_pct"])
        if best_prec is None or prec > best_prec:
            best_prec = prec
            best_agent = get_agent_type(track_lookup.get(pid, ""))
    return best_prec, best_agent


def build_full_pool_regret(
    selection_regret: dict[str, Any],
    best_oracle_q: float,
    active_25_rsel: float,
    iid_25_rsel: float,
    merged_df: pd.DataFrame,
) -> list[dict[str, Any]]:
    overall_dict = selection_regret.get("selection_regret_overall")
    if isinstance(overall_dict, dict) and overall_dict:
        label_map = {
            "Feedback Metric Selection (Noisy Val)": ("Feedback Metric (Noisy Validation)", False),
            "Feedback Metric Selection (Unsupervised)": ("Feedback Metric (Unsupervised)", False),
            "Unsupervised Selection": ("Unsupervised Selection (Held-Out)", False),
            "IID Selection": ("IID Selection (10-Seed Avg)", True),
            "Active Selection": ("Active Selection (10-Seed Avg)", True),
        }
        rows = []
        for raw_key, info in overall_dict.items():
            display_name, is_multi = label_map.get(raw_key, (raw_key, False))
            q_as = float(
                info.get("mean_seed_test_score")
                if is_multi and "mean_seed_test_score" in info
                else info.get("selected_program_test_score", 0.0)
            )
            r_sel = float(
                info.get("mean_seed_regret")
                if is_multi and "mean_seed_regret" in info
                else info.get("selection_regret", max(0.0, best_oracle_q - q_as))
            )
            rows.append(
                {
                    "strategy": display_name,
                    "selected_program": str(info.get("selected_program", "")),
                    "selected_score": round(q_as, 6),
                    "selection_regret": round(r_sel, 6),
                }
            )
        return sorted(rows, key=lambda x: x["selection_regret"])

    full_pool = selection_regret.get("full_pool") or selection_regret.get("overall")
    if isinstance(full_pool, list) and full_pool:
        rows = []
        for item in full_pool:
            q_as = float(item.get("q_as", item.get("oracle_pr_auc", 0.0)))
            r_sel = float(item.get("r_sel", item.get("selection_regret", max(0.0, best_oracle_q - q_as))))
            rows.append(
                {
                    "strategy": str(item.get("strategy", item.get("selection_strategy", "Unknown"))),
                    "selected_program": str(item.get("program_id", "")),
                    "selected_score": round(q_as, 6),
                    "selection_regret": round(r_sel, 6),
                }
            )
        return sorted(rows, key=lambda x: x["selection_regret"])

    noisy_pool = merged_df[merged_df["feedback_metric"] == "noisy_validation_pr_auc"].sort_values("proxy_score", ascending=False)
    unsup_pool = merged_df[merged_df["feedback_metric"] == "unsupervised_metric"].sort_values("proxy_score", ascending=False)
    noisy_fb_q = float(noisy_pool.iloc[0]["oracle_pr_auc"]) if not noisy_pool.empty else 0.0
    unsup_fb_q = float(unsup_pool.iloc[0]["oracle_pr_auc"]) if not unsup_pool.empty else 0.0

    rows = [
        {"strategy": "Active Selection (10-Seed Avg)", "selected_program": "", "selected_score": round(best_oracle_q - active_25_rsel, 6), "selection_regret": round(active_25_rsel, 6)},
        {"strategy": "Feedback Metric (Noisy Validation)", "selected_program": "", "selected_score": round(noisy_fb_q, 6), "selection_regret": round(max(0.0, best_oracle_q - noisy_fb_q), 6)},
        {"strategy": "IID Selection (10-Seed Avg)", "selected_program": "", "selected_score": round(best_oracle_q - iid_25_rsel, 6), "selection_regret": round(iid_25_rsel, 6)},
        {"strategy": "Feedback Metric (Unsupervised)", "selected_program": "", "selected_score": round(unsup_fb_q, 6), "selection_regret": round(max(0.0, best_oracle_q - unsup_fb_q), 6)},
    ]
    return sorted(rows, key=lambda x: x["selection_regret"])


def resolve_track_winner(
    track: str, selection_regret: dict[str, Any], oracle_df: pd.DataFrame
) -> tuple[str, str, float, str, float] | None:
    track_oracle = oracle_df[oracle_df["track"] == track].sort_values("oracle_pr_auc", ascending=False)
    if track_oracle.empty:
        return None
    a_star_pid = str(track_oracle.iloc[0]["program_id"])
    a_star_score = float(track_oracle.iloc[0]["oracle_pr_auc"])

    regret_by_track = selection_regret.get("selection_regret_by_track", {}).get(track, {})
    strat_map = [
        ("Feedback", regret_by_track.get("Feedback Metric Selection", {})),
        ("Unsupervised", regret_by_track.get("Unsupervised Selection", {})),
        ("IID", regret_by_track.get("IID Selection", {})),
        ("Active", regret_by_track.get("Active Selection", {})),
    ]
    valid_strats = [(n, info) for n, info in strat_map if info]
    if valid_strats:
        as_selector, as_info = min(valid_strats, key=lambda x: float(x[1].get("selection_regret", 999.0)))
        as_pid = str(as_info.get("selected_program", a_star_pid))
        as_score = float(as_info.get("selected_program_test_score", a_star_score))
    else:
        as_selector, as_pid, as_score = "Oracle", a_star_pid, a_star_score
    return as_pid, as_selector, as_score, a_star_pid, a_star_score


def downsample_pr(scores: np.ndarray, held_out_y: np.ndarray, max_points: int = 250) -> dict[str, Any]:
    prec, rec, thr = precision_recall_curve(held_out_y, scores)
    ap = float(average_precision_score(held_out_y, scores))
    thr_aligned = np.append(thr, 1.0)
    if len(rec) > max_points:
        idx = np.linspace(0, len(rec) - 1, max_points, dtype=int)
        rec, prec, thr_aligned = rec[idx], prec[idx], thr_aligned[idx]
    return {
        "ap": round(ap, 6),
        "recall_pct": [round(float(x) * 100.0, 2) for x in rec],
        "precision_pct": [round(float(x) * 100.0, 2) for x in prec],
        "thresholds": [round(float(x), 4) for x in thr_aligned],
    }


def export_split(base_dir: Path, split_tag: str) -> dict[str, Any]:
    oracle_path = resolve_first_existing(
        [
            base_dir / "results" / "test_oracle" / split_tag / f"oracle_scores_{split_tag}.csv",
            base_dir / "results" / "test_oracle" / split_tag / "oracle_scores.csv",
            base_dir / "results" / "test_oracle" / "oracle_scores.csv",
        ]
    )
    regret_path = resolve_first_existing(
        [
            base_dir / "results" / "test_oracle" / split_tag / f"selection_regret_{split_tag}.json",
            base_dir / "results" / "test_oracle" / split_tag / "selection_regret.json",
            base_dir / "results" / "test_oracle" / "selection_regret.json",
        ]
    )
    budget_path = resolve_first_existing(
        [
            base_dir / "results" / "performance_analysis" / split_tag / f"budget_scaling_{split_tag}.csv",
            base_dir / "results" / "performance_analysis" / split_tag / "budget_scaling.csv",
            base_dir / "results" / "performance_analysis" / "budget_scaling.csv",
        ]
    )
    metrics_path = resolve_first_existing(
        [
            base_dir / "results" / "performance_analysis" / split_tag / f"performance_metrics_{split_tag}.json",
            base_dir / "results" / "performance_analysis" / split_tag / "performance_metrics.json",
            base_dir / "results" / "performance_analysis" / "additional_metrics.json",
        ]
    )
    pool_path = resolve_first_existing(
        [
            base_dir / "candidate_pool" / split_tag / "candidate_pool.json",
            base_dir / "candidate_pool" / "candidate_pool.json",
        ]
    )
    held_out_path = resolve_first_existing(
        [
            base_dir / "data" / "hidden" / "held_out_y.csv",
            base_dir / "held_out_y.csv",
        ]
    )

    required = {
        "oracle_scores": oracle_path,
        "selection_regret": regret_path,
        "budget_scaling": budget_path,
        "performance_metrics": metrics_path,
        "candidate_pool": pool_path,
        "held_out_y": held_out_path,
    }
    missing = [name for name, path in required.items() if path is None]
    if missing:
        raise FileNotFoundError(f"[{split_tag}] Missing required file(s): {', '.join(missing)}")

    oracle_df = pd.read_csv(oracle_path)
    budget_df = pd.read_csv(budget_path).sort_values("budget").reset_index(drop=True)
    held_out_y = pd.read_csv(held_out_path)["isFraud"].to_numpy(dtype=np.int8)
    selection_regret = json.loads(regret_path.read_text(encoding="utf-8-sig"))
    performance_metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    candidate_pool = json.loads(pool_path.read_text(encoding="utf-8-sig"))
    splits_summary = load_splits_summary(base_dir, split_tag)

    pool_df = pd.DataFrame(candidate_pool)
    pool_cols = ["program_id", "feedback_metric", "proxy_score"]
    if "method_label" in pool_df.columns:
        pool_cols.append("method_label")
    merged_df = oracle_df.merge(pool_df[pool_cols], on="program_id", how="left").sort_values("oracle_rank").reset_index(drop=True)

    method_label_map = {
        str(r["program_id"]): (str(r.get("method_label", "")).strip() or str(r["program_id"]))
        for _, r in pool_df.iterrows()
    }

    preds_map: dict[str, np.ndarray] = {}
    for _, row in oracle_df.iterrows():
        pid = str(row["program_id"])
        pred_path = resolve_pred_path(base_dir, split_tag, pid, str(row["track"]))
        if pred_path is not None:
            arr = np.load(pred_path)
            if arr.ndim == 2 and arr.shape[1] == len(held_out_y):
                preds_map[pid] = arr.astype(np.float32, copy=False)

    warm_start_score = performance_metrics.get("measure_1_warm_start_gap", {}).get("overall", {}).get("warm_start_score")
    if warm_start_score is not None:
        warm_start_score = float(warm_start_score)
    else:
        ws_mask = oracle_df["program_id"].map(is_warm_start_id)
        warm_start_score = float(oracle_df.loc[ws_mask, "oracle_pr_auc"].mean()) if ws_mask.any() else None

    warm_names = [
        strip_baseline_suffix(method_label_map.get(str(pid), str(pid)))
        for pid in pool_df["program_id"]
        if is_warm_start_id(str(pid))
    ]
    warm_start_name = warm_names[0] if warm_names else ""

    ranked_oracle = oracle_df.sort_values("oracle_pr_auc", ascending=False).reset_index(drop=True)
    best_row = ranked_oracle.iloc[0]
    best_pid = str(best_row["program_id"])
    best_oracle_q = float(best_row["oracle_pr_auc"])
    best_track = str(best_row["track"])
    lift_pct = (
        round(100.0 * (best_oracle_q - warm_start_score) / warm_start_score, 2)
        if warm_start_score is not None and warm_start_score > 0
        else None
    )

    b25 = budget_df[budget_df["budget"] == 25]
    if not b25.empty:
        active_25_rsel = float(b25.iloc[0]["active_mean_regret"])
        iid_25_rsel = float(b25.iloc[0]["iid_mean_regret"])
    else:
        active_25_rsel = float(budget_df["active_mean_regret"].mean())
        iid_25_rsel = float(budget_df["iid_mean_regret"].mean())

    valid_mults = budget_df[budget_df["iid_avg_fraud"] > 0]
    max_fraud_mult = float((valid_mults["active_avg_fraud"] / valid_mults["iid_avg_fraud"]).max()) if not valid_mults.empty else None

    best_p1_val, best_p1_agent = compute_best_precision_at_1(preds_map, held_out_y, oracle_df)

    held_out_rows = int(selection_regret.get("held_out_size", splits_summary.get("held_out_rows", len(held_out_y))))
    held_out_fraud = int(selection_regret.get("held_out_fraud_count", splits_summary.get("held_out_fraud", int(held_out_y.sum()))))
    held_out_fraud_pct = (100.0 * held_out_fraud / held_out_rows) if held_out_rows > 0 else 0.0

    pool_rows_raw = splits_summary.get("historical_pool_rows")
    total_rows_raw = splits_summary.get("total_rows")
    if pool_rows_raw is not None:
        pool_rows = int(pool_rows_raw)
        total_rows = int(total_rows_raw) if total_rows_raw is not None else pool_rows + held_out_rows
    elif total_rows_raw is not None:
        total_rows = int(total_rows_raw)
        pool_rows = max(0, total_rows - held_out_rows)
    else:
        pool_rows, total_rows = 0, held_out_rows

    pool_fraud_raw = splits_summary.get("historical_pool_fraud")
    total_fraud_raw = splits_summary.get("total_fraud")
    if pool_fraud_raw is not None:
        pool_fraud = int(pool_fraud_raw)
        total_fraud = int(total_fraud_raw) if total_fraud_raw is not None else pool_fraud + held_out_fraud
    elif total_fraud_raw is not None:
        total_fraud = int(total_fraud_raw)
        pool_fraud = max(0, total_fraud - held_out_fraud)
    else:
        pool_fraud, total_fraud = 0, held_out_fraud

    total_fraud_pct = (100.0 * total_fraud / total_rows) if total_rows > 0 else 0.0
    pool_fraud_pct = (100.0 * pool_fraud / pool_rows) if pool_rows > 0 else 0.0

    split_block = splits_summary.get("splits", {}).get(split_tag, splits_summary)
    seed_0_info = split_block.get("seeds", {}).get("seed_0", {})
    ratio = parse_split_ratio(split_tag)
    derived_labeled = int(round(pool_rows * ratio)) if (ratio is not None and pool_rows > 0) else 0
    labeled_rows = int(seed_0_info.get("labeled_set_rows", split_block.get("labeled_set_rows", derived_labeled)))
    labeled_fraud_pct = float(seed_0_info.get("labeled_set_fraud_pct", pool_fraud_pct))
    unlabeled_rows = int(seed_0_info.get("unlabeled_set_rows", max(0, pool_rows - labeled_rows)))

    track_counts = oracle_df["track"].value_counts().to_dict()
    regret_rows = build_full_pool_regret(selection_regret, best_oracle_q, active_25_rsel, iid_25_rsel, merged_df)

    budget_rows = [
        {
            "budget": int(r["budget"]),
            "active_mean_regret": safe_float(r["active_mean_regret"]),
            "active_sd_regret": safe_float(r["active_sd_regret"]),
            "iid_mean_regret": safe_float(r["iid_mean_regret"]),
            "iid_sd_regret": safe_float(r["iid_sd_regret"]),
            "active_avg_fraud": safe_float(r["active_avg_fraud"]),
            "iid_avg_fraud": safe_float(r["iid_avg_fraud"]),
        }
        for _, r in budget_df.iterrows()
    ]

    warm_candidates = [pid for pid in preds_map if is_warm_start_id(pid)]
    warm_pid = warm_candidates[0] if warm_candidates else None
    pr_tracks: list[dict[str, Any]] = []
    for tr in [t for t in TRACKS if t in oracle_df["track"].unique()]:
        win = resolve_track_winner(tr, selection_regret, oracle_df)
        if win is None:
            continue
        as_pid, as_selector, as_score, a_star_pid, a_star_score = win
        if as_pid not in preds_map or a_star_pid not in preds_map:
            continue
        entry: dict[str, Any] = {
            "track": tr,
            "option_label": format_model_option(strip_baseline_suffix(method_label_map.get(as_pid, as_pid)), tr),
            "as_program": as_pid,
            "as_label": strip_baseline_suffix(method_label_map.get(as_pid, as_pid)),
            "as_selector": as_selector,
            "as_score": round(as_score, 6),
            "as_curve": downsample_pr(preds_map[as_pid].mean(axis=0), held_out_y),
            "a_star_program": a_star_pid,
            "a_star_label": strip_baseline_suffix(method_label_map.get(a_star_pid, a_star_pid)),
            "a_star_score": round(a_star_score, 6),
            "a_star_curve": downsample_pr(preds_map[a_star_pid].mean(axis=0), held_out_y)
            if a_star_pid != as_pid
            else None,
        }
        if warm_pid is not None:
            ws_match = oracle_df.loc[oracle_df["program_id"] == warm_pid, "oracle_pr_auc"]
            ws_curve = downsample_pr(preds_map[warm_pid].mean(axis=0), held_out_y)
            entry["warm"] = {
                "program_id": warm_pid,
                "label": strip_baseline_suffix(method_label_map.get(warm_pid, warm_pid)),
                "score": round(float(ws_match.iloc[0]) if not ws_match.empty else ws_curve["ap"], 6),
                "curve": ws_curve,
            }
        pr_tracks.append(entry)

    # Use measure_3_feedback_correlation metadata first (matches app_old.py)
    corr_meta = performance_metrics.get("measure_3_feedback_correlation", {})

    def build_corr_block(metric_key: str, meta_key: str, display_name: str) -> dict[str, Any]:
        sub = merged_df[merged_df["feedback_metric"] == metric_key].dropna(subset=["proxy_score", "oracle_pr_auc"])
        px = sub["proxy_score"].to_numpy(dtype=float)
        py = sub["oracle_pr_auc"].to_numpy(dtype=float)
        meta_block = corr_meta.get(meta_key, {}) if isinstance(corr_meta, dict) else {}
        r_raw = meta_block.get("pearson_r")
        r_val = float(r_raw) if r_raw is not None and np.isfinite(float(r_raw)) else safe_pearson(px, py)
        guide_label = format_search_guide(meta_block.get("guide_quality"), r_val)
        trendline = None
        if len(px) >= 2 and float(np.std(px)) > 1e-12:
            slope, intercept = np.polyfit(px, py, 1)
            x0, x1 = float(px.min()), float(px.max())
            trendline = {
                "x": [round(x0, 6), round(x1, 6)],
                "y": [round(float(slope * x0 + intercept), 6), round(float(slope * x1 + intercept), 6)],
            }
        points = [
            {
                "x": round(float(row["proxy_score"]), 6),
                "y": round(float(row["oracle_pr_auc"]), 6),
                "agent": get_agent_type(str(row["track"])),
                "label": method_label_map.get(str(row["program_id"]), str(row["program_id"])),
            }
            for _, row in sub.iterrows()
        ]
        return {
            "name": display_name,
            "pearson_r": round(r_val, 4) if r_val is not None else None,
            "guide_label": guide_label,
            "points": points,
            "trendline": trendline,
        }

    selected_pid: str | None = None
    selected_strategy = ""
    for row in regret_rows:
        cand = row["selected_program"]
        if cand and cand in preds_map:
            selected_pid = cand
            selected_strategy = row["strategy"]
            break
    if selected_pid is None:
        fallbacks = [pid for pid in ranked_oracle["program_id"] if pid in preds_map and not is_warm_start_id(pid)]
        if fallbacks:
            selected_pid = str(fallbacks[0])
            selected_strategy = "Best Available Oracle"

    daily_impact = None
    if selected_pid is not None and warm_pid is not None:
        capacities = list(range(1, 11))
        daily_impact = {
            "selected_program": selected_pid,
            "selected_label": strip_baseline_suffix(method_label_map.get(selected_pid, selected_pid)),
            "selected_strategy": selected_strategy,
            "warm_program": warm_pid,
            "warm_label": strip_baseline_suffix(method_label_map.get(warm_pid, warm_pid)),
            "selected_curve": compute_alert_curve(preds_map[selected_pid].mean(axis=0), held_out_y, capacities),
            "warm_curve": compute_alert_curve(preds_map[warm_pid].mean(axis=0), held_out_y, capacities),
        }

    return {
        "meta": {
            "split": split_tag,
            "label": build_split_label(split_tag, splits_summary),
            "valid_models": int(len(oracle_df)),
            "max_fraud_mult": round(max_fraud_mult, 2) if max_fraud_mult is not None else None,
            "best_p1_pct": round(best_p1_val, 1) if best_p1_val is not None else None,
            "best_p1_agent": best_p1_agent,
            "warm_start_score": round(warm_start_score, 6) if warm_start_score is not None else None,
            "warm_start_name": warm_start_name,
            "best_oracle_score": round(best_oracle_q, 6),
            "best_agent_type": get_agent_type(best_track),
            "best_feedback_type": get_feedback_type(track=best_track),
            "best_model_name": strip_baseline_suffix(method_label_map.get(best_pid, best_pid)),
            "lift_pct": lift_pct,
        },
        "sankey": {
            "total_rows": total_rows,
            "total_fraud": total_fraud,
            "total_fraud_pct": round(total_fraud_pct, 2),
            "held_rows": held_out_rows,
            "held_fraud": held_out_fraud,
            "held_pct": round(held_out_fraud_pct, 2),
            "pool_rows": pool_rows,
            "pool_fraud": pool_fraud,
            "pool_pct": round(pool_fraud_pct, 2),
            "labeled_rows": labeled_rows,
            "labeled_pct": round(labeled_fraud_pct, 2),
            "unlabeled_rows": unlabeled_rows,
        },
        "program_search": {
            "groups": ["AgentSL", "AgentSSL"],
            "noisy_counts": [int(track_counts.get("AgentSL_N", 0)), int(track_counts.get("AgentSSL_N", 0))],
            "unsup_counts": [int(track_counts.get("AgentSL_U", 0)), int(track_counts.get("AgentSSL_U", 0))],
        },
        "regret": regret_rows,
        "budget_scaling": budget_rows,
        "pr_curves": pr_tracks,
        "feedback_correlation": {
            "y_max": round(float(merged_df["oracle_pr_auc"].max()) * 1.12, 4) if not merged_df.empty else 1.0,
            "noisy": build_corr_block("noisy_validation_pr_auc", "noisy_validation_all", "Noisy Validation"),
            "unsup": build_corr_block("unsupervised_metric", "unsupervised_metrics_all", "Unsupervised Metrics"),
        },
        "daily_impact": daily_impact,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export precomputed fraud-detection case study data to static JSON.")
    parser.add_argument("--base-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder (default: <base-dir>/site/data)")
    args = parser.parse_args()

    base_dir = args.base_dir.resolve()
    out_dir = (args.out_dir or (base_dir / "site" / "data")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = discover_available_splits(base_dir)
    manifest_splits = []
    for split_tag in splits:
        payload = export_split(base_dir, split_tag)
        out_path = out_dir / f"{split_tag}.json"
        out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        size_kb = out_path.stat().st_size / 1024.0
        manifest_splits.append({"split": split_tag, "label": payload["meta"]["label"], "file": f"{split_tag}.json"})
        print(f"Wrote {out_path} ({size_kb:.1f} KB)")

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"splits": manifest_splits}, indent=2), encoding="utf-8")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
