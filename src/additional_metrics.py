from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from select_program import (
    BASE_SEED,
    active_disagreement_sample,
    compute_vote_disagreement,
    evaluate_multi_seed_pool,
    stratified_sample_indices,
)

ROOT_DIR = SRC_DIR.parent
HIDDEN_DIR = ROOT_DIR / "data" / "hidden"

DATA_SEEDS = [0, 1, 2]
TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]
DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}
DEFAULT_BUDGETS = [5, 10, 25, 50, 100]
DEFAULT_NUM_SEEDS = 10
WIDTH = 75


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
    return 0.0 if abs(val) < 1e-12 else float(val)


def parse_budgets(argv: list[str]) -> list[int]:
    if "--budgets" in argv:
        idx = argv.index("--budgets")
        if idx + 1 < len(argv):
            parsed = sorted(
                {int(x.strip()) for x in argv[idx + 1].split(",") if x.strip()}
            )
            if parsed and parsed[0] >= 2:
                return parsed
    return DEFAULT_BUDGETS


def parse_num_seeds(argv: list[str]) -> int:
    if "--seeds" in argv:
        idx = argv.index("--seeds")
        if idx + 1 < len(argv):
            val = int(argv[idx + 1])
            if val >= 1:
                return val
    return DEFAULT_NUM_SEEDS


def load_candidates_and_preds(
    candidates: list[dict],
    held_out_y: np.ndarray,
    pool_dir: Path,
) -> tuple[list[dict], dict[str, np.ndarray], dict[str, dict]]:
    expected_shape = (len(DATA_SEEDS), len(held_out_y))
    valid_entries: list[dict] = []
    preds_map: dict[str, np.ndarray] = {}
    oracle_map: dict[str, dict] = {}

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
        valid_entries.append(entry)
        preds_map[pid] = preds.astype(np.float64, copy=False)
        oracle_map[pid] = {
            "program_id": pid,
            "track": track,
            "feedback_metric": entry.get("feedback_metric", ""),
            "proxy_score": float(entry.get("proxy_score", 0.0)),
            "oracle_score": float(np.mean(seed_scores)),
            "oracle_sd": float(np.std(seed_scores)),
        }

    return valid_entries, preds_map, oracle_map


def compute_warmstart_gap(oracle_map: dict[str, dict]) -> dict:
    by_track: dict[str, dict] = {}
    warm_scores_all: list[float] = []

    for track in TRACKS:
        items = [v for v in oracle_map.values() if v["track"] == track]
        if not items:
            continue
        best_item = max(items, key=lambda x: x["oracle_score"])
        warm_items = [x for x in items if "warmstart" in x["program_id"].lower()]
        warm_q = warm_items[0]["oracle_score"] if warm_items else None
        if warm_q is not None:
            warm_scores_all.append(warm_q)

        gap = clean_zero(best_item["oracle_score"] - warm_q) if warm_q is not None else None
        rel_pct = (100.0 * gap / warm_q) if (warm_q is not None and warm_q > 1e-12) else None

        by_track[track] = {
            "warm_start_score": round(warm_q, 6) if warm_q is not None else None,
            "best_program": best_item["program_id"],
            "best_oracle_score": round(best_item["oracle_score"], 6),
            "gain_over_warm_start": round(gap, 6) if gap is not None else None,
            "gain_pct": round(rel_pct, 2) if rel_pct is not None else None,
        }

    overall_best = max(oracle_map.values(), key=lambda x: x["oracle_score"])
    overall_warm = float(np.mean(warm_scores_all)) if warm_scores_all else None
    overall_gap = (
        clean_zero(overall_best["oracle_score"] - overall_warm)
        if overall_warm is not None
        else None
    )
    overall_rel = (
        (100.0 * overall_gap / overall_warm)
        if (overall_warm is not None and overall_warm > 1e-12)
        else None
    )

    return {
        "by_track": by_track,
        "overall": {
            "warm_start_score": round(overall_warm, 6) if overall_warm is not None else None,
            "best_program": overall_best["program_id"],
            "best_track": overall_best["track"],
            "best_oracle_score": round(overall_best["oracle_score"], 6),
            "gain_over_warm_start": round(overall_gap, 6) if overall_gap is not None else None,
            "gain_pct": round(overall_rel, 2) if overall_rel is not None else None,
        },
    }


def compute_warmstart_vs_selected(
    oracle_map: dict[str, dict],
    warm_gap: dict,
    selection_path: Path,
) -> dict | None:
    if not selection_path.exists():
        return None

    sel = json.loads(selection_path.read_text(encoding="utf-8"))
    fb = sel.get("feedback_metric_selection", {})
    unsup = sel.get("unsupervised_selection", {})
    iid = sel.get("iid_selection", {})
    act = sel.get("active_selection", {})

    by_track: dict[str, dict] = {}
    for track in TRACKS:
        if track not in warm_gap["by_track"]:
            continue

        candidates: list[tuple[str, str]] = []
        for label, block in [
            ("Active", act.get("by_track", {}).get(track)),
            ("IID", iid.get("by_track", {}).get(track)),
            ("Unsupervised", unsup.get("by_track", {}).get(track)),
            ("Feedback", fb.get("by_track", {}).get(track)),
        ]:
            if isinstance(block, dict) and block.get("program_id") in oracle_map:
                candidates.append((label, block["program_id"]))

        if not candidates:
            continue

        best_q = warm_gap["by_track"][track]["best_oracle_score"]
        warm_q = warm_gap["by_track"][track]["warm_start_score"]

        winner_label, winner_pid = min(
            candidates,
            key=lambda item: clean_zero(best_q - oracle_map[item[1]]["oracle_score"]),
        )
        q_as = oracle_map[winner_pid]["oracle_score"]
        regret = clean_zero(best_q - q_as)
        gain = clean_zero(q_as - warm_q) if warm_q is not None else None
        gain_pct = (100.0 * gain / warm_q) if (gain is not None and warm_q and warm_q > 1e-12) else None

        by_track[track] = {
            "winning_selector": winner_label,
            "selected_program": winner_pid,
            "warm_start_score": warm_q,
            "selected_score": round(q_as, 6),
            "regret": round(regret, 6),
            "gain_over_warm_start": round(gain, 6) if gain is not None else None,
            "gain_pct": round(gain_pct, 2) if gain_pct is not None else None,
        }

    overall_candidates: list[tuple[str, str]] = []
    fb_ov = fb.get("overall_by_feedback_family", {})
    for label, block in [
        ("Active", act.get("overall")),
        ("IID", iid.get("overall")),
        ("Unsupervised", unsup.get("overall")),
        ("Feedback (Noisy Val)", fb_ov.get("noisy_validation_pr_auc")),
        ("Feedback (Unsup.)", fb_ov.get("unsupervised_metric")),
    ]:
        if isinstance(block, dict) and block.get("program_id") in oracle_map:
            overall_candidates.append((label, block["program_id"]))

    overall_info: dict | None = None
    if overall_candidates:
        ov_best_q = warm_gap["overall"]["best_oracle_score"]
        ov_warm_q = warm_gap["overall"]["warm_start_score"]

        ov_label, ov_pid = min(
            overall_candidates,
            key=lambda item: clean_zero(ov_best_q - oracle_map[item[1]]["oracle_score"]),
        )
        ov_q_as = oracle_map[ov_pid]["oracle_score"]
        ov_regret = clean_zero(ov_best_q - ov_q_as)
        ov_gain = clean_zero(ov_q_as - ov_warm_q) if ov_warm_q is not None else None
        ov_gain_pct = (
            (100.0 * ov_gain / ov_warm_q)
            if (ov_gain is not None and ov_warm_q and ov_warm_q > 1e-12)
            else None
        )

        overall_info = {
            "winning_selector": ov_label,
            "selected_program": ov_pid,
            "selected_track": oracle_map[ov_pid]["track"],
            "warm_start_score": ov_warm_q,
            "selected_score": round(ov_q_as, 6),
            "regret": round(ov_regret, 6),
            "gain_over_warm_start": round(ov_gain, 6) if ov_gain is not None else None,
            "gain_pct": round(ov_gain_pct, 2) if ov_gain_pct is not None else None,
        }

    return {
        "by_track": by_track,
        "overall": overall_info,
    }


def extract_pr_curve_points(
    held_out_y: np.ndarray,
    preds_3seeds: np.ndarray,
    max_points: int = 300,
) -> list[dict[str, float]]:
    mean_scores = np.mean(preds_3seeds, axis=0)
    precision, recall, thresholds = precision_recall_curve(held_out_y, mean_scores)

    # Pair each threshold with its corresponding precision/recall
    p_vals = precision[:-1]
    r_vals = recall[:-1]
    t_vals = thresholds

    if len(t_vals) == 0:
        return []

    if len(t_vals) > max_points:
        idx = np.unique(np.linspace(0, len(t_vals) - 1, max_points, dtype=int))
        p_vals = p_vals[idx]
        r_vals = r_vals[idx]
        t_vals = t_vals[idx]

    return [
        {
            "r": round(float(r), 4),
            "p": round(float(p), 4),
            "t": round(float(t), 6),
        }
        for r, p, t in zip(r_vals, p_vals, t_vals)
    ]


def save_interactive_pr_plot(
    held_out_y: np.ndarray,
    preds_map: dict[str, np.ndarray],
    oracle_map: dict[str, dict],
    warm_gap: dict,
    warm_vs_as: dict | None,
    pr_html_path: Path,
    split_tag: str,
) -> str | None:
    if warm_vs_as is None:
        return None

    track_payload: dict[str, dict] = {}
    for track in TRACKS:
        if track not in warm_gap["by_track"] or track not in warm_vs_as["by_track"]:
            continue

        star_pid = warm_gap["by_track"][track]["best_program"]
        as_pid = warm_vs_as["by_track"][track]["selected_program"]
        if star_pid not in preds_map or as_pid not in preds_map:
            continue

        track_payload[track] = {
            "track": track,
            "as_program": as_pid,
            "as_selector": warm_vs_as["by_track"][track]["winning_selector"],
            "as_pr_auc": round(oracle_map[as_pid]["oracle_score"], 4),
            "as_points": extract_pr_curve_points(held_out_y, preds_map[as_pid]),
            "a_star_program": star_pid,
            "a_star_pr_auc": round(oracle_map[star_pid]["oracle_score"], 4),
            "a_star_points": extract_pr_curve_points(held_out_y, preds_map[star_pid]),
        }

    if not track_payload:
        return None

    payload_json = json.dumps(track_payload)
    first_track = next(iter(track_payload.keys()))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Precision-Recall Curves: As vs A* ({split_tag})</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      margin: 24px auto;
      max-width: 900px;
      padding: 0 16px;
      color: #1f2937;
      background: #ffffff;
    }}
    .header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 16px;
    }}
    h1 {{
      font-size: 20px;
      margin: 0;
    }}
    .controls {{
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 14px;
    }}
    select {{
      padding: 6px 10px;
      font-size: 14px;
      border: 1px solid #d1d5db;
      border-radius: 6px;
      background: #fff;
    }}
    .legend {{
      display: flex;
      flex-wrap: wrap;
      gap: 20px;
      font-size: 13px;
      margin-bottom: 12px;
      padding: 10px 12px;
      background: #f9fafb;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
    }}
    .legend-item {{
      display: flex;
      align-items: center;
      gap: 8px;
    }}
    .swatch-as {{
      width: 24px;
      height: 3px;
      background: #1f77b4;
      display: inline-block;
    }}
    .swatch-star {{
      width: 24px;
      height: 0;
      border-top: 3px dashed #d95f02;
      display: inline-block;
    }}
    .chart-wrap {{
      position: relative;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 12px;
      background: #fff;
    }}
    svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
    .tooltip {{
      position: absolute;
      pointer-events: none;
      background: rgba(17, 24, 39, 0.92);
      color: #fff;
      padding: 8px 10px;
      border-radius: 6px;
      font-size: 12px;
      line-height: 1.45;
      display: none;
      white-space: nowrap;
      z-index: 10;
    }}
  </style>
</head>
<body>
  <div class="header">
    <h1>Precision–Recall Curve: Selected (A<sub>s</sub>) vs. Oracle (A*) &mdash; {split_tag}</h1>
    <div class="controls">
      <label for="trackSelect"><strong>Track:</strong></label>
      <select id="trackSelect"></select>
    </div>
  </div>

  <div class="legend" id="legendBox"></div>

  <div class="chart-wrap" id="chartWrap">
    <svg id="prSvg" viewBox="0 0 760 460"></svg>
    <div class="tooltip" id="tooltip"></div>
  </div>

  <script>
    const DATA = {payload_json};
    const trackSelect = document.getElementById("trackSelect");
    const legendBox = document.getElementById("legendBox");
    const svg = document.getElementById("prSvg");
    const tooltip = document.getElementById("tooltip");
    const chartWrap = document.getElementById("chartWrap");

    Object.keys(DATA).forEach(t => {{
      const opt = document.createElement("option");
      opt.value = t;
      opt.textContent = t;
      trackSelect.appendChild(opt);
    }});
    trackSelect.value = "{first_track}";

    const W = 760, H = 460;
    const M = {{ top: 24, right: 28, bottom: 52, left: 64 }};
    const PW = W - M.left - M.right;
    const PH = H - M.top - M.bottom;

    function sx(r) {{ return M.left + r * PW; }}
    function sy(p) {{ return M.top + (1 - p) * PH; }}

    function buildPath(pts) {{
      if (!pts.length) return "";
      return pts.map((pt, i) => `${{i === 0 ? "M" : "L"}}${{sx(pt.r).toFixed(2)}},${{sy(pt.p).toFixed(2)}}`).join(" ");
    }}

    function nearestPoint(pts, targetR) {{
      let best = pts[0], bestDist = Infinity;
      for (const pt of pts) {{
        const d = Math.abs(pt.r - targetR);
        if (d < bestDist) {{ bestDist = d; best = pt; }}
      }}
      return best;
    }}

    function render(track) {{
      const d = DATA[track];
      legendBox.innerHTML = `
        <div class="legend-item">
          <span class="swatch-as"></span>
          <span><strong>A<sub>s</sub> (${{d.as_selector}}):</strong> ${{d.as_program}} &mdash; PR-AUC = ${{d.as_pr_auc.toFixed(4)}}</span>
        </div>
        <div class="legend-item">
          <span class="swatch-star"></span>
          <span><strong>A* (Oracle):</strong> ${{d.a_star_program}} &mdash; PR-AUC = ${{d.a_star_pr_auc.toFixed(4)}}</span>
        </div>
      `;

      let grid = "";
      for (let i = 0; i <= 5; i++) {{
        const v = i * 0.2;
        const x = sx(v), y = sy(v);
        grid += `<line x1="${{M.left}}" y1="${{y}}" x2="${{W - M.right}}" y2="${{y}}" stroke="#e5e7eb" stroke-dasharray="4,4"/>`;
        grid += `<line x1="${{x}}" y1="${{M.top}}" x2="${{x}}" y2="${{H - M.bottom}}" stroke="#e5e7eb" stroke-dasharray="4,4"/>`;
        grid += `<text x="${{M.left - 10}}" y="${{y + 4}}" text-anchor="end" font-size="12" fill="#4b5563">${{(v * 100).toFixed(0)}}%</text>`;
        grid += `<text x="${{x}}" y="${{H - M.bottom + 20}}" text-anchor="middle" font-size="12" fill="#4b5563">${{(v * 100).toFixed(0)}}%</text>`;
      }}

      svg.innerHTML = `
        ${{grid}}
        <rect x="${{M.left}}" y="${{M.top}}" width="${{PW}}" height="${{PH}}" fill="none" stroke="#9ca3af"/>
        <path d="${{buildPath(d.a_star_points)}}" fill="none" stroke="#d95f02" stroke-width="2.5" stroke-dasharray="7,5"/>
        <path d="${{buildPath(d.as_points)}}" fill="none" stroke="#1f77b4" stroke-width="2.5"/>
        <circle id="dotStar" r="5" fill="#d95f02" stroke="#fff" stroke-width="1.5" style="display:none"/>
        <circle id="dotAs" r="5" fill="#1f77b4" stroke="#fff" stroke-width="1.5" style="display:none"/>
        <text x="${{M.left + PW / 2}}" y="${{H - 10}}" text-anchor="middle" font-size="13" font-weight="600" fill="#111827">Recall (%)</text>
        <text x="18" y="${{M.top + PH / 2}}" text-anchor="middle" font-size="13" font-weight="600" fill="#111827" transform="rotate(-90 18 ${{M.top + PH / 2}})">Precision (%)</text>
        <rect id="hoverZone" x="${{M.left}}" y="${{M.top}}" width="${{PW}}" height="${{PH}}" fill="transparent" style="cursor:crosshair"/>
      `;

      const hoverZone = document.getElementById("hoverZone");
      const dotAs = document.getElementById("dotAs");
      const dotStar = document.getElementById("dotStar");

      hoverZone.addEventListener("mousemove", (evt) => {{
        const rect = svg.getBoundingClientRect();
        const scaleX = W / rect.width;
        const mouseX = (evt.clientX - rect.left) * scaleX;
        const rHover = Math.max(0, Math.min(1, (mouseX - M.left) / PW));

        const ptAs = nearestPoint(d.as_points, rHover);
        const ptStar = nearestPoint(d.a_star_points, rHover);

        dotAs.setAttribute("cx", sx(ptAs.r));
        dotAs.setAttribute("cy", sy(ptAs.p));
        dotAs.style.display = "block";

        dotStar.setAttribute("cx", sx(ptStar.r));
        dotStar.setAttribute("cy", sy(ptStar.p));
        dotStar.style.display = "block";

        tooltip.innerHTML = `
          <div><strong>A<sub>s</sub> (${{d.as_selector}}):</strong> P=${{(ptAs.p * 100).toFixed(1)}}% | R=${{(ptAs.r * 100).toFixed(1)}}% | Thr=${{ptAs.t.toFixed(4)}}</div>
          <div><strong>A* (Oracle):</strong> P=${{(ptStar.p * 100).toFixed(1)}}% | R=${{(ptStar.r * 100).toFixed(1)}}% | Thr=${{ptStar.t.toFixed(4)}}</div>
        `;
        tooltip.style.display = "block";

        const wrapRect = chartWrap.getBoundingClientRect();
        let left = evt.clientX - wrapRect.left + 14;
        if (left + tooltip.offsetWidth > wrapRect.width - 10) {{
          left = evt.clientX - wrapRect.left - tooltip.offsetWidth - 14;
        }}
        tooltip.style.left = `${{Math.max(8, left)}}px`;
        tooltip.style.top = `${{Math.max(8, evt.clientY - wrapRect.top - 24)}}px`;
      }});

      hoverZone.addEventListener("mouseleave", () => {{
        dotAs.style.display = "none";
        dotStar.style.display = "none";
        tooltip.style.display = "none";
      }});
    }}

    trackSelect.addEventListener("change", () => render(trackSelect.value));
    render(trackSelect.value);
  </script>
</body>
</html>
"""
    pr_html_path.write_text(html, encoding="utf-8")
    return str(pr_html_path.relative_to(ROOT_DIR))


def run_budget_scaling(
    valid_entries: list[dict],
    preds_map: dict[str, np.ndarray],
    oracle_map: dict[str, dict],
    held_out_y: np.ndarray,
    budgets: list[int],
    num_seeds: int,
) -> dict:
    n_rows = len(held_out_y)
    pool_ids = [e["program_id"] for e in valid_entries]
    pool_best_q = max(v["oracle_score"] for v in oracle_map.values())

    disagreement = compute_vote_disagreement(pool_ids, preds_map)
    contested_rows = int(np.sum(disagreement > 0.0))

    rows: list[dict] = []
    for budget in budgets:
        if budget > n_rows:
            continue

        iid_res = evaluate_multi_seed_pool(
            valid_entries,
            preds_map,
            held_out_y,
            lambda run_seed, b=budget: (stratified_sample_indices(held_out_y, b, run_seed), None),
            num_seeds=num_seeds,
            seed_offset=BASE_SEED,
        )
        act_res = evaluate_multi_seed_pool(
            valid_entries,
            preds_map,
            held_out_y,
            lambda run_seed, b=budget: active_disagreement_sample(disagreement, b, run_seed),
            num_seeds=num_seeds,
            seed_offset=BASE_SEED + 900,
        )

        iid_regrets = [
            clean_zero(pool_best_q - oracle_map[w["program_id"]]["oracle_score"])
            for w in iid_res["per_seed_winners"]
        ]
        act_regrets = [
            clean_zero(pool_best_q - oracle_map[w["program_id"]]["oracle_score"])
            for w in act_res["per_seed_winners"]
        ]

        iid_mean = float(np.mean(iid_regrets))
        iid_sd = float(np.std(iid_regrets))
        act_mean = float(np.mean(act_regrets))
        act_sd = float(np.std(act_regrets))

        if abs(act_mean - iid_mean) < 1e-9:
            winner = "Tie"
        elif act_mean < iid_mean:
            winner = "Active"
        else:
            winner = "IID"

        rows.append(
            {
                "budget": int(budget),
                "iid_mean_regret": round(iid_mean, 6),
                "iid_sd_regret": round(iid_sd, 6),
                "iid_avg_fraud": iid_res["avg_revealed_fraud"],
                "active_mean_regret": round(act_mean, 6),
                "active_sd_regret": round(act_sd, 6),
                "active_avg_fraud": act_res["avg_revealed_fraud"],
                "winner": winner,
            }
        )

    return {
        "num_seeds": num_seeds,
        "contested_rows": contested_rows,
        "budgets_evaluated": [r["budget"] for r in rows],
        "iid_mean_sd_across_budgets": round(
            float(np.mean([r["iid_sd_regret"] for r in rows])), 6
        ),
        "active_mean_sd_across_budgets": round(
            float(np.mean([r["active_sd_regret"] for r in rows])), 6
        ),
        "rows": rows,
    }


def safe_pearson(xs: np.ndarray, ys: np.ndarray) -> float | None:
    if len(xs) < 3 or float(np.std(xs)) <= 1e-12 or float(np.std(ys)) <= 1e-12:
        return None
    val = float(np.corrcoef(xs, ys)[0, 1])
    return round(val, 4) if np.isfinite(val) else None


def evaluate_guide_quality(r: float | None) -> str:
    if r is None:
        return "N/A"
    if r >= 0.70:
        return "Reliable guide"
    if r >= 0.30:
        return "Partial guide"
    if r > -0.30:
        return "Unreliable / random"
    return "Misleading guide"


def compute_feedback_correlation(oracle_map: dict[str, dict]) -> dict:
    groups = [
        (
            "Noisy validation (all)",
            "noisy_validation_all",
            [v for v in oracle_map.values() if v["feedback_metric"] == "noisy_validation_pr_auc"],
        ),
        (
            "Unsupervised (all)",
            "unsupervised_metrics_all",
            [v for v in oracle_map.values() if v["feedback_metric"] == "unsupervised_metric"],
        ),
        ("AgentSL_N", "AgentSL_N", [v for v in oracle_map.values() if v["track"] == "AgentSL_N"]),
        ("AgentSL_U", "AgentSL_U", [v for v in oracle_map.values() if v["track"] == "AgentSL_U"]),
        ("AgentSSL_N", "AgentSSL_N", [v for v in oracle_map.values() if v["track"] == "AgentSSL_N"]),
        ("AgentSSL_U", "AgentSSL_U", [v for v in oracle_map.values() if v["track"] == "AgentSSL_U"]),
    ]

    results: dict[str, dict] = {}
    for label, key, items in groups:
        xs = np.array([x["proxy_score"] for x in items], dtype=np.float64)
        ys = np.array([x["oracle_score"] for x in items], dtype=np.float64)
        r_val = safe_pearson(xs, ys)
        results[key] = {
            "label": label,
            "pearson_r": r_val,
            "guide_quality": evaluate_guide_quality(r_val),
        }

    return results


def save_plots(
    budget_results: dict,
    oracle_map: dict[str, dict],
    budget_plot_path: Path,
    corr_plot_path: Path,
) -> list[str]:
    saved: list[str] = []
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return saved

    rows = budget_results["rows"]
    xs = np.array([r["budget"] for r in rows], dtype=float)
    iid_m = np.array([r["iid_mean_regret"] for r in rows], dtype=float)
    iid_s = np.array([r["iid_sd_regret"] for r in rows], dtype=float)
    act_m = np.array([r["active_mean_regret"] for r in rows], dtype=float)
    act_s = np.array([r["active_sd_regret"] for r in rows], dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(xs, iid_m, marker="o", label="IID Selection", color="#d95f02", linewidth=2)
    ax.fill_between(xs, np.maximum(0, iid_m - iid_s), iid_m + iid_s, color="#d95f02", alpha=0.18)
    ax.plot(xs, act_m, marker="s", label="Active Selection", color="#1b9e77", linewidth=2)
    ax.fill_between(xs, np.maximum(0, act_m - act_s), act_m + act_s, color="#1b9e77", alpha=0.20)
    ax.set_title("Selection Regret (Rsel) vs. Label Budget (10 Seeds)")
    ax.set_xlabel("Label Budget (Held-Out Set Queries)")
    ax.set_ylabel("Selection Regret Rsel (Lower is Better)")
    ax.set_xticks(xs)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(budget_plot_path, dpi=150)
    plt.close(fig)
    saved.append(str(budget_plot_path.relative_to(ROOT_DIR)))

    noisy_items = [
        v for v in oracle_map.values() if v["feedback_metric"] == "noisy_validation_pr_auc"
    ]
    unsup_items = [
        v for v in oracle_map.values() if v["feedback_metric"] == "unsupervised_metric"
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    panels = [
        (axes[0], noisy_items, "Noisy validation proxy scores (F)", "#1f77b4"),
        (axes[1], unsup_items, "Unsupervised metrics proxy scores (F)", "#d62728"),
    ]
    for ax_p, items, title, color in panels:
        px = np.array([x["proxy_score"] for x in items], dtype=float)
        py = np.array([x["oracle_score"] for x in items], dtype=float)
        r_val = safe_pearson(px, py)
        ax_p.scatter(px, py, color=color, alpha=0.8, s=45)
        if len(px) >= 2 and float(np.std(px)) > 1e-12:
            slope, intercept = np.polyfit(px, py, 1)
            x_line = np.linspace(px.min(), px.max(), 50)
            ax_p.plot(x_line, slope * x_line + intercept, color="black", linestyle="--", linewidth=1.5)
        r_str = f"r = {r_val:+.4f}" if r_val is not None else "r = N/A"
        ax_p.set_title(f"{title}\n({r_str})")
        ax_p.set_xlabel("Proxy score (F)")
        ax_p.grid(True, linestyle="--", alpha=0.4)
    axes[0].set_ylabel("Oracle score (Held-Out Set PR-AUC)")
    fig.tight_layout()
    fig.savefig(corr_plot_path, dpi=150)
    plt.close(fig)
    saved.append(str(corr_plot_path.relative_to(ROOT_DIR)))

    return saved


def main() -> None:
    split_tag = parse_split_flag(sys.argv)
    budgets = parse_budgets(sys.argv)
    num_seeds = parse_num_seeds(sys.argv)

    pool_dir = ROOT_DIR / "candidate_pool" / split_tag
    results_dir = ROOT_DIR / "results" / "performance_analysis" / split_tag
    pool_json_path = pool_dir / "candidate_pool.json"
    selection_path = ROOT_DIR / "results" / "program_selection" / split_tag / "program_selection.json"
    metrics_json_path = results_dir / "performance_metrics.json"
    budget_csv_path = results_dir / "budget_scaling.csv"
    report_txt_path = results_dir / "performance_summary.txt"
    budget_plot_path = results_dir / "budget_scaling.png"
    corr_plot_path = results_dir / "feedback_correlation.png"
    pr_html_path = results_dir / "pr_curve_interactive.html"

    results_dir.mkdir(parents=True, exist_ok=True)

    held_out_y_path = HIDDEN_DIR / "held_out_y.csv"
    if not held_out_y_path.exists():
        raise FileNotFoundError(f"Missing hidden labels: {held_out_y_path}")
    if not pool_json_path.exists():
        raise FileNotFoundError(f"Missing candidate pool: {pool_json_path}")

    held_out_y = pd.read_csv(held_out_y_path)["isFraud"].to_numpy(dtype=int)
    candidates = json.loads(pool_json_path.read_text(encoding="utf-8"))

    valid_entries, preds_map, oracle_map = load_candidates_and_preds(candidates, held_out_y, pool_dir)
    if not oracle_map:
        raise RuntimeError(f"No cached test predictions found under {pool_dir}/<track>/test_preds/")

    warm_gap = compute_warmstart_gap(oracle_map)
    warm_vs_as = compute_warmstart_vs_selected(oracle_map, warm_gap, selection_path)
    budget_res = run_budget_scaling(
        valid_entries, preds_map, oracle_map, held_out_y, budgets, num_seeds
    )
    corr_res = compute_feedback_correlation(oracle_map)
    plot_files = save_plots(budget_res, oracle_map, budget_plot_path, corr_plot_path)
    pr_html_rel = save_interactive_pr_plot(
        held_out_y, preds_map, oracle_map, warm_gap, warm_vs_as, pr_html_path, split_tag
    )
    if pr_html_rel is not None:
        plot_files.append(pr_html_rel)

    pd.DataFrame(budget_res["rows"]).to_csv(budget_csv_path, index=False)

    full_report = {
        "split": split_tag,
        "held_out_size": len(held_out_y),
        "total_candidates_scored": len(oracle_map),
        "measure_1_warm_start_gap": warm_gap,
        "measure_1b_warm_start_vs_selected": warm_vs_as,
        "measure_2_budget_scaling": budget_res,
        "measure_3_feedback_correlation": corr_res,
        "saved_plots": plot_files,
    }
    metrics_json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    lines: list[str] = [
        "=" * WIDTH,
        f"PERFORMANCE ANALYSIS: ADDITIONAL MEASURES ({split_tag})",
        "=" * WIDTH,
        f"Split          : {split_tag}",
        f"Candidate pool : {len(oracle_map)} programs (cached test_preds)",
        "",
        "-" * WIDTH,
        "1. WARM-START TEMPLATE VS. BEST ORACLE SCORE Q(A*)",
        "   Gain = Q(A*) - Warm-Start (PR-AUC lift; higher is better)",
        "-" * WIDTH,
        f"{'Track':<14} | {'Warm-Start':>14} | {'Best Q(A*)':>14} | {'Gain':>24}",
        f"{'-'*14}-+-{'-'*14}-+-{'-'*14}-+-{'-'*24}",
    ]

    for track in TRACKS:
        if track not in warm_gap["by_track"]:
            continue
        t = warm_gap["by_track"][track]
        w_str = f"{t['warm_start_score']:.4f}" if t["warm_start_score"] is not None else "N/A"
        if t["gain_over_warm_start"] is not None and t["gain_pct"] is not None:
            g_str = f"{t['gain_over_warm_start']:+.4f} ({t['gain_pct']:+.1f}%)"
        else:
            g_str = "N/A"
        lines.append(
            f"{track:<14} | {w_str:>14} | {t['best_oracle_score']:>14.4f} | {g_str:>24}"
        )

    ov = warm_gap["overall"]
    ov_w = f"{ov['warm_start_score']:.4f} PR-AUC" if ov["warm_start_score"] is not None else "N/A"
    if ov["gain_over_warm_start"] is not None and ov["gain_pct"] is not None:
        ov_g = f"{ov['gain_over_warm_start']:+.4f} PR-AUC ({ov['gain_pct']:+.1f}% lift)"
    else:
        ov_g = "N/A"

    lines.extend(
        [
            "-" * WIDTH,
            f"Best Program     : {ov['best_program']} ({ov['best_oracle_score']:.4f} PR-AUC)",
            f"Warm-Start Score : {ov_w}",
            f"Gain             : {ov_g}",
            "",
            "-" * WIDTH,
            "1B. WARM-START TEMPLATE VS. WINNING SELECTED MODEL Q(As)",
            "    Lowest-regret selector per track; Gain = Q(As) - Warm-Start",
            "-" * WIDTH,
        ]
    )

    if warm_vs_as is None:
        lines.append(
            f"    [Skipped] Missing {selection_path.relative_to(ROOT_DIR)}. Run select_program.py first."
        )
    else:
        lines.extend(
            [
                f"{'Track':<12} | {'Selector':<12} | {'Warm-Start':>10} | {'Q(As)':>8} | {'Gain':>21}",
                f"{'-'*12}-+-{'-'*12}-+-{'-'*10}-+-{'-'*8}-+-{'-'*21}",
            ]
        )
        for track in TRACKS:
            if track not in warm_vs_as["by_track"]:
                continue
            t = warm_vs_as["by_track"][track]
            w_str = f"{t['warm_start_score']:.4f}" if t["warm_start_score"] is not None else "N/A"
            if t["gain_over_warm_start"] is not None and t["gain_pct"] is not None:
                g_str = f"{t['gain_over_warm_start']:+.4f} ({t['gain_pct']:+.1f}%)"
            else:
                g_str = "N/A"
            lines.append(
                f"{track:<12} | {t['winning_selector']:<12} | {w_str:>10} | {t['selected_score']:>8.4f} | {g_str:>21}"
            )
        ov_as = warm_vs_as["overall"]
        if ov_as is not None:
            ov_as_w = f"{ov_as['warm_start_score']:.4f} PR-AUC" if ov_as["warm_start_score"] is not None else "N/A"
            if ov_as["gain_over_warm_start"] is not None and ov_as["gain_pct"] is not None:
                ov_as_g = f"{ov_as['gain_over_warm_start']:+.4f} PR-AUC ({ov_as['gain_pct']:+.1f}% lift)"
            else:
                ov_as_g = "N/A"
            lines.extend(
                [
                    "-" * WIDTH,
                    f"Winning Overall  : {ov_as['selected_program']} via {ov_as['winning_selector']} ({ov_as['selected_score']:.4f} PR-AUC)",
                    f"Warm-Start Score : {ov_as_w}",
                    f"Gain             : {ov_as_g}",
                ]
            )

    lines.extend(
        [
            "",
            "-" * WIDTH,
            f"2. BUDGET SCALING & SEED CONSISTENCY ({num_seeds} Seeds, Full Pool)",
            "   Rsel = Mean (+/-SD) regret across seeds (lower is better)",
            "   Fraud Caught = Avg fraud found in budget (IID / Active)",
            "-" * WIDTH,
            f"{'Budget':>6} | {'IID Selection Rsel':<18} | {'Active Selection Rsel':<21} | {'Fraud Caught':>12} | {'Winner':<6}",
            f"{'-'*6}-+-{'-'*18}-+-{'-'*21}-+-{'-'*12}-+-{'-'*6}",
        ]
    )

    for r in budget_res["rows"]:
        iid_col = f"{r['iid_mean_regret']:.4f} (+/-{r['iid_sd_regret']:.4f})"
        act_col = f"{r['active_mean_regret']:.4f} (+/-{r['active_sd_regret']:.4f})"
        frd_col = f"{r['iid_avg_fraud']:>4.1f} / {r['active_avg_fraud']:>4.1f}"
        lines.append(
            f"{r['budget']:>6} | {iid_col:<18} | {act_col:<21} | {frd_col:>12} | {r['winner']:<6}"
        )

    lines.extend(
        [
            "-" * WIDTH,
            f"Avg Seed SD (IID Selection)    : {budget_res['iid_mean_sd_across_budgets']:.4f}",
            f"Avg Seed SD (Active Selection) : {budget_res['active_mean_sd_across_budgets']:.4f}",
            "",
            "-" * WIDTH,
            "3. FEEDBACK CORRELATION (Proxy Score F vs. Oracle Score)",
            "   Pearson r (-1.0 to +1.0): +1.0 = reliable, -1.0 = backwards",
            "-" * WIDTH,
            f"{'Feedback Group':<30} | {'Pearson r':>12} | {'Guide Quality':<27}",
            f"{'-'*30}-+-{'-'*12}-+-{'-'*27}",
        ]
    )

    for key in [
        "noisy_validation_all",
        "unsupervised_metrics_all",
        "AgentSL_N",
        "AgentSL_U",
        "AgentSSL_N",
        "AgentSSL_U",
    ]:
        c = corr_res[key]
        r_str = f"{c['pearson_r']:+.4f}" if c["pearson_r"] is not None else "N/A"
        lines.append(
            f"{c['label']:<30} | {r_str:>12} | {c['guide_quality']:<27}"
        )

    lines.extend(
        [
            "",
            "=" * WIDTH,
            f"PERFORMANCE ANALYSIS COMPLETE ({split_tag})",
            "=" * WIDTH,
            f"JSON   : {metrics_json_path.relative_to(ROOT_DIR)}",
            f"CSV    : {budget_csv_path.relative_to(ROOT_DIR)}",
            f"Report : {report_txt_path.relative_to(ROOT_DIR)}",
        ]
    )
    for pf in plot_files:
        lines.append(f"Plot   : {pf}")

    report_text = "\n".join(lines) + "\n"
    report_txt_path.write_text(report_text, encoding="utf-8")
    print(report_text, end="")


if __name__ == "__main__":
    main()
