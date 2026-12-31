import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT_DIR = Path(__file__).resolve().parent.parent
HIDDEN_DIR = ROOT_DIR / "data" / "hidden"

DATA_SEEDS = [0, 1, 2]
TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]
DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}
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


def clean_zero(val: float) -> float:
    cleaned = 0.0 if abs(val) < 1e-12 else float(val)
    return 0.0 if cleaned == 0.0 else cleaned + 0.0


def fmt_num(val: float, decimals: int = 4) -> str:
    return f"{clean_zero(val):.{decimals}f}"


def compute_oracle_scores(
    candidates: list[dict],
    held_out_y: np.ndarray,
    pool_dir: Path,
) -> dict[str, dict]:
    oracle_map: dict[str, dict] = {}
    expected_shape = (len(DATA_SEEDS), len(held_out_y))

    for entry in candidates:
        pid = entry["program_id"]
        track = entry["track"]
        pred_file = pool_dir / track / "test_preds" / f"{pid}.npy"
        if not pred_file.exists():
            continue

        preds = np.load(pred_file)
        if preds.shape != expected_shape or not np.isfinite(preds).all():
            continue

        seed_scores = [
            float(average_precision_score(held_out_y, preds[s]))
            for s in range(len(DATA_SEEDS))
        ]
        oracle_map[pid] = {
            "program_id": pid,
            "track": track,
            "oracle_score": float(np.mean(seed_scores)),
            "oracle_sd": float(np.std(seed_scores)),
        }

    return oracle_map


def eval_choice(pid: str, best_oracle: float, oracle_map: dict[str, dict]) -> dict:
    if pid not in oracle_map:
        raise KeyError(f"Program '{pid}' missing from Oracle scores.")
    test_score = oracle_map[pid]["oracle_score"]
    regret = clean_zero(best_oracle - test_score)
    return {
        "selected_program": pid,
        "selected_track": oracle_map[pid]["track"],
        "selected_program_test_score": clean_zero(round(test_score, 6)),
        "best_oracle_score": clean_zero(round(best_oracle, 6)),
        "selection_regret": clean_zero(round(regret, 6)),
    }


def eval_multi_seed(block: dict, best_oracle: float, oracle_map: dict[str, dict]) -> dict:
    res = eval_choice(block["program_id"], best_oracle, oracle_map)
    seed_winners = block.get("per_seed_winners", [])

    seed_scores = []
    seed_regrets = []
    for item in seed_winners:
        pid = item["program_id"]
        if pid in oracle_map:
            q_as = oracle_map[pid]["oracle_score"]
            seed_scores.append(q_as)
            seed_regrets.append(clean_zero(best_oracle - q_as))

    if seed_regrets:
        res["mean_seed_test_score"] = clean_zero(round(float(np.mean(seed_scores)), 6))
        res["mean_seed_regret"] = clean_zero(round(float(np.mean(seed_regrets)), 6))
        res["sd_seed_regret"] = clean_zero(round(float(np.std(seed_regrets)), 6))
    else:
        res["mean_seed_test_score"] = res["selected_program_test_score"]
        res["mean_seed_regret"] = res["selection_regret"]
        res["sd_seed_regret"] = 0.0

    return res


def main() -> None:
    split_tag = parse_split_flag(sys.argv)
    pool_dir = ROOT_DIR / "candidate_pool" / split_tag
    results_dir = ROOT_DIR / "results" / "test_oracle" / split_tag
    pool_json_path = pool_dir / "candidate_pool.json"
    default_selection_path = ROOT_DIR / "results" / "program_selection" / split_tag / "program_selection.json"
    regret_json_path = results_dir / "selection_regret.json"
    oracle_scores_csv_path = results_dir / "oracle_scores.csv"
    report_txt_path = results_dir / "test_oracle_summary.txt"

    selection_path = default_selection_path
    if "--selection-file" in sys.argv:
        idx = sys.argv.index("--selection-file")
        if idx + 1 < len(sys.argv):
            selection_path = Path(sys.argv[idx + 1])

    held_out_y_path = HIDDEN_DIR / "held_out_y.csv"
    if not held_out_y_path.exists():
        raise FileNotFoundError(f"Missing hidden labels: {held_out_y_path}")
    if not pool_json_path.exists():
        raise FileNotFoundError(f"Missing Candidate Pool: {pool_json_path}")
    if not selection_path.exists():
        raise FileNotFoundError(f"Missing Program Selection file: {selection_path}")

    results_dir.mkdir(parents=True, exist_ok=True)

    held_out_y = pd.read_csv(held_out_y_path)["isFraud"].to_numpy(dtype=int)
    candidates = json.loads(pool_json_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    oracle_map = compute_oracle_scores(candidates, held_out_y, pool_dir)
    if not oracle_map:
        raise RuntimeError(f"No valid test_preds found under {pool_dir}/<track>/test_preds/")

    lines: list[str] = [
        "=" * WIDTH,
        f"TEST ORACLE & SELECTION REGRET ({split_tag})",
        "=" * WIDTH,
        f"Split          : {split_tag}",
        f"Held-Out Set   : {len(held_out_y):,} rows ({int(held_out_y.sum()):,} fraud)",
        f"Candidate Pool : {len(oracle_map)} programs scored (PR-AUC)",
        "",
        "-" * WIDTH,
        "1. BEST ORACLE SCORE BY TRACK",
        "   Q(A*) = Highest Held-Out Set PR-AUC in track (higher is better)",
        "-" * WIDTH,
        f"{'Track':<12} | {'Best Program (A*)':<34} | {'Best Q(A*)':>10}",
        f"{'-'*12}-+-{'-'*34}-+-{'-'*10}",
    ]

    track_best: dict[str, dict] = {}
    for track in TRACKS:
        items = [v for v in oracle_map.values() if v["track"] == track]
        if not items:
            continue
        best = max(items, key=lambda x: x["oracle_score"])
        track_best[track] = {
            "best_program": best["program_id"],
            "best_oracle_score": clean_zero(round(best["oracle_score"], 6)),
        }
        lines.append(
            f"{track:<12} | {best['program_id']:<34} | {fmt_num(best['oracle_score']):>10}"
        )

    overall_best = max(oracle_map.values(), key=lambda x: x["oracle_score"])
    pool_best_q = overall_best["oracle_score"]
    lines.append("-" * WIDTH)
    lines.append(
        f"Best Oracle Q(A*) : {overall_best['program_id']} ({fmt_num(pool_best_q)})"
    )

    lines.extend([
        "",
        "-" * WIDTH,
        "2. SELECTION REGRET BY TRACK (Rsel = Q(A*) - Q(As))",
        "   Q(As) = Selected program Held-Out Set PR-AUC (higher is better)",
        "   Rsel  = Selection regret; 10-seed rows show mean across seeds (lower is better)",
        "-" * WIDTH,
    ])

    regret_by_track: dict[str, dict] = {}
    for track in TRACKS:
        if track not in track_best:
            continue
        best_q = track_best[track]["best_oracle_score"]
        best_pid = track_best[track]["best_program"]

        fb = eval_choice(
            selection["feedback_metric_selection"]["by_track"][track]["program_id"],
            best_q,
            oracle_map,
        )
        un = eval_choice(
            selection["unsupervised_selection"]["by_track"][track]["program_id"],
            best_q,
            oracle_map,
        )
        iid = eval_multi_seed(
            selection["iid_selection"]["by_track"][track], best_q, oracle_map
        )
        act = eval_multi_seed(
            selection["active_selection"]["by_track"][track], best_q, oracle_map
        )

        strategy_rows = [
            ("Feedback Metric Selection", fb, False),
            ("Unsupervised Selection", un, False),
            ("IID Selection (10-seed avg)", iid, True),
            ("Active Selection (10-seed avg)", act, True),
        ]

        strat_w = max(len("Selection Strategy"), *(len(n) for n, _, _ in strategy_rows))
        prog_w = max(len("Selected (As)"), *(len(i["selected_program"]) for _, i, _ in strategy_rows))

        lines.append(f"[{track}] Best Oracle: {best_pid} (Q(A*) = {fmt_num(best_q)})")
        lines.append(
            f"  {'Selection Strategy':<{strat_w}} | {'Selected (As)':<{prog_w}} | {'Q(As)':>6} | {'Rsel':>6}"
        )
        lines.append(f"  {'-'*strat_w}-+-{'-'*prog_w}-+-{'-'*6}-+-{'-'*6}")

        scored_entries: list[tuple[float, str, str]] = []
        for name, info, is_multi in strategy_rows:
            q_val = info["mean_seed_test_score"] if is_multi else info["selected_program_test_score"]
            r_val = info["mean_seed_regret"] if is_multi else info["selection_regret"]
            scored_entries.append((clean_zero(round(r_val, 6)), name, info["selected_program"]))
            lines.append(
                f"  {name:<{strat_w}} | {info['selected_program']:<{prog_w}} | {fmt_num(q_val):>6} | {fmt_num(r_val):>6}"
            )

        min_r = min(x[0] for x in scored_entries)
        winners = [x for x in scored_entries if x[0] == min_r]
        winner_names = ", ".join(x[1] for x in winners)
        winner_progs = ", ".join(dict.fromkeys(x[2] for x in winners))

        regret_by_track[track] = {
            "best_program": best_pid,
            "best_oracle_score": clean_zero(round(best_q, 6)),
            "best_selection_strategy": winner_names,
            "lowest_regret": clean_zero(min_r),
            "Feedback Metric Selection": fb,
            "Unsupervised Selection": un,
            "IID Selection": iid,
            "Active Selection": act,
        }

        lines.append("  " + "-" * (WIDTH - 2))
        lines.append(
            f"  Best ({track}): {winner_names} -> {winner_progs} (Rsel = {fmt_num(min_r)})"
        )
        lines.append("")

    lines.extend([
        "-" * WIDTH,
        f"3. FULL POOL SELECTION REGRET (Best Q(A*) = {fmt_num(pool_best_q)})",
        "   Q(As) = Selected program Held-Out Set PR-AUC (higher is better)",
        "   Rsel  = Selection regret; 10-seed rows show mean across seeds (lower is better)",
        "-" * WIDTH,
    ])

    regret_overall: dict[str, dict] = {}
    fb_fam = selection["feedback_metric_selection"]["overall_by_feedback_family"]

    if "noisy_validation_pr_auc" in fb_fam:
        regret_overall["Feedback Metric Selection (Noisy Val)"] = eval_choice(
            fb_fam["noisy_validation_pr_auc"]["program_id"], pool_best_q, oracle_map
        )
    if "unsupervised_metric" in fb_fam:
        regret_overall["Feedback Metric Selection (Unsupervised)"] = eval_choice(
            fb_fam["unsupervised_metric"]["program_id"], pool_best_q, oracle_map
        )
    regret_overall["Unsupervised Selection"] = eval_choice(
        selection["unsupervised_selection"]["overall"]["program_id"],
        pool_best_q,
        oracle_map,
    )
    regret_overall["IID Selection"] = eval_multi_seed(
        selection["iid_selection"]["overall"], pool_best_q, oracle_map
    )
    regret_overall["Active Selection"] = eval_multi_seed(
        selection["active_selection"]["overall"], pool_best_q, oracle_map
    )

    overall_rows = [
        ("Feedback Metric (Noisy Val)", "Feedback Metric Selection (Noisy Val)", False),
        ("Feedback Metric (Unsup.)", "Feedback Metric Selection (Unsupervised)", False),
        ("Unsupervised Selection", "Unsupervised Selection", False),
        ("IID Selection (10-seed avg)", "IID Selection", True),
        ("Active Selection (10-seed avg)", "Active Selection", True),
    ]
    active_overall_rows = [(lbl, regret_overall[k], m) for lbl, k, m in overall_rows if k in regret_overall]
    o_strat_w = max(len("Selection Strategy"), *(len(lbl) for lbl, _, _ in active_overall_rows))
    o_prog_w = max(len("Selected (As)"), *(len(inf["selected_program"]) for _, inf, _ in active_overall_rows))

    lines.append(
        f"{'Selection Strategy':<{o_strat_w}} | {'Selected (As)':<{o_prog_w}} | {'Q(As)':>6} | {'Rsel':>6}"
    )
    lines.append(f"{'-'*o_strat_w}-+-{'-'*o_prog_w}-+-{'-'*6}-+-{'-'*6}")

    overall_entries: list[tuple[float, str, str]] = []
    for label, info, is_multi in active_overall_rows:
        q_val = info["mean_seed_test_score"] if is_multi else info["selected_program_test_score"]
        r_val = info["mean_seed_regret"] if is_multi else info["selection_regret"]
        overall_entries.append((clean_zero(round(r_val, 6)), label, info["selected_program"]))
        lines.append(
            f"{label:<{o_strat_w}} | {info['selected_program']:<{o_prog_w}} | {fmt_num(q_val):>6} | {fmt_num(r_val):>6}"
        )

    min_overall_r = min(x[0] for x in overall_entries)
    overall_winners = [x for x in overall_entries if x[0] == min_overall_r]
    overall_winner_names = ", ".join(x[1] for x in overall_winners)
    overall_winner_progs = ", ".join(dict.fromkeys(x[2] for x in overall_winners))
    lines.append("-" * WIDTH)
    lines.append(
        f"Best Overall : {overall_winner_names} -> {overall_winner_progs} (Rsel = {fmt_num(min_overall_r)})"
    )

    sorted_programs = sorted(
        oracle_map.values(), key=lambda x: x["oracle_score"], reverse=True
    )
    oracle_scores = []
    for rank, item in enumerate(sorted_programs, start=1):
        oracle_scores.append(
            {
                "oracle_rank": rank,
                "program_id": item["program_id"],
                "track": item["track"],
                "oracle_pr_auc": clean_zero(round(item["oracle_score"], 6)),
                "oracle_sd": clean_zero(round(item["oracle_sd"], 6)),
                "selection_regret": clean_zero(
                    round(clean_zero(pool_best_q - item["oracle_score"]), 6)
                ),
            }
        )

    pd.DataFrame(oracle_scores).to_csv(oracle_scores_csv_path, index=False)

    report = {
        "split": split_tag,
        "held_out_size": len(held_out_y),
        "held_out_fraud_count": int(held_out_y.sum()),
        "total_candidates_scored": len(oracle_map),
        "overall_best_oracle": {
            "program_id": overall_best["program_id"],
            "track": overall_best["track"],
            "best_oracle_score": clean_zero(round(pool_best_q, 6)),
        },
        "best_overall_selection_strategy": {
            "strategy": overall_winner_names,
            "selected_program": overall_winner_progs,
            "selection_regret": clean_zero(min_overall_r),
        },
        "track_best_oracle": track_best,
        "selection_regret_overall": regret_overall,
        "selection_regret_by_track": regret_by_track,
        "oracle_scores": oracle_scores,
    }
    regret_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines.extend([
        "",
        "=" * WIDTH,
        f"TEST ORACLE EVALUATION COMPLETE ({split_tag})",
        "=" * WIDTH,
        f"Saved JSON   : {regret_json_path.relative_to(ROOT_DIR)}",
        f"Saved CSV    : {oracle_scores_csv_path.relative_to(ROOT_DIR)}",
        f"Saved Report : {report_txt_path.relative_to(ROOT_DIR)}",
    ])

    report_text = "\n".join(lines) + "\n"
    report_txt_path.write_text(report_text, encoding="utf-8")
    print(report_text, end="", flush=True)


if __name__ == "__main__":
    main()
