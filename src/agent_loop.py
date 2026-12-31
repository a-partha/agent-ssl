import json
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
warnings.filterwarnings("ignore", message=".*cat_feature.*")
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError as exc:
    raise ImportError(
        "[FAIL] Missing 'python-dotenv'. Install it with: pip install python-dotenv"
    ) from exc

from openai import OpenAI

ROOT_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = ROOT_DIR / ".env"
WARM_START_PATH = ROOT_DIR / "src" / "warm_start.py"
EVALUATE_SCRIPT_PATH = ROOT_DIR / "src" / "evaluate.py"

MODEL_NAME = "nvidia/nemotron-3.5-lightning-30b-a3b"
BASE_URL = "https://integrate.api.nvidia.com/v1"
EXECUTION_TIMEOUT_SEC = 120
MEMORY_BUDGET_MB = 4096
TARGET_METRIC = "PR-AUC"
TRACKS = ["AgentSL_N", "AgentSL_U", "AgentSSL_N", "AgentSSL_U"]
OPERATORS = ["Draft", "Debug", "Improve", "Analyze"]
DEFAULT_SPLIT = "pct_1"
VALID_SPLITS = {"pct_1", "pct_10"}

NUM_DRAFTS = 5
NUM_IMPROVES = 5
MAX_DEBUG_DEPTH = 5
STALL_PATIENCE = 3
FENCE = chr(96) * 3
BANNER_WIDTH = 72
SEP = " | "

load_dotenv(dotenv_path=ENV_PATH)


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
    return ROOT_DIR / "results" / "program_search" / split_tag


def track_programs_dir(split_tag: str, track: str) -> Path:
    return get_pool_dir(split_tag) / track / "programs"


def track_meta_dir(split_tag: str, track: str) -> Path:
    return get_pool_dir(split_tag) / track / "meta"


def print_banner(title: str) -> None:
    line = "=" * BANNER_WIDTH
    print(f"\n{line}\n  {title}\n{line}", flush=True)


def print_track_header(track: str, metric_name: str, index: int, total: int, split_tag: str) -> None:
    line = "-" * BANNER_WIDTH
    header = SEP.join([f"TRACK [{index}/{total}]: {track:<12}", f"Split: {split_tag}", f"Feedback: {metric_name}"])
    print(f"\n{line}\n  {header}\n{line}", flush=True)


def format_one_line(text: str, max_len: int = 105) -> str:
    clean = " ".join(text.strip().split())
    if len(clean) <= max_len:
        return clean
    return clean[: max_len - 3] + "..."


def ensure_pool_dirs(split_tag: str) -> None:
    get_results_dir(split_tag).mkdir(parents=True, exist_ok=True)
    pool_dir = get_pool_dir(split_tag)
    for track in TRACKS:
        for sub in ("programs", "meta", "val_preds", "test_preds"):
            (pool_dir / track / sub).mkdir(parents=True, exist_ok=True)


def reset_candidate_pool(split_tag: str) -> list[dict]:
    pool_dir = get_pool_dir(split_tag)
    for track in TRACKS:
        track_dir = pool_dir / track
        if track_dir.exists():
            shutil.rmtree(track_dir)
    for legacy in ("programs", "meta", "preds", "held_out_preds"):
        legacy_dir = pool_dir / legacy
        if legacy_dir.exists():
            shutil.rmtree(legacy_dir)
    ensure_pool_dirs(split_tag)
    save_candidate_pool([], split_tag)
    return []


def get_feedback_metric_name(track: str) -> str:
    if track in {"AgentSL_N", "AgentSSL_N"}:
        return "noisy_validation_pr_auc"
    if track in {"AgentSL_U", "AgentSSL_U"}:
        return "unsupervised_metric"
    raise ValueError(f"Unsupported track '{track}'. Choose from {TRACKS}.")


def get_llm_client() -> OpenAI:
    api_key = os.environ.get("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            f"[FAIL] NVIDIA_API_KEY not found. Add NVIDIA_API_KEY=your_key to {ENV_PATH} "
            "or set $env:NVIDIA_API_KEY in PowerShell."
        )
    return OpenAI(base_url=BASE_URL, api_key=api_key)


def load_warm_start_code() -> str:
    if not WARM_START_PATH.exists():
        raise FileNotFoundError(f"[FAIL] Missing warm-start template: {WARM_START_PATH}")
    return WARM_START_PATH.read_text(encoding="utf-8")


def extract_code(text: str) -> str:
    pattern_py = FENCE + r"python\s*(.*?)\s*" + FENCE
    match = re.search(pattern_py, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    pattern_any = FENCE + r"\s*(.*?)\s*" + FENCE
    match = re.search(pattern_any, text, re.DOTALL)
    return match.group(1).strip() if match else ""


def call_llm(prompt: str, temperature: float = 0.6, top_p: float = 0.95) -> str:
    client = get_llm_client()
    for attempt in range(3):
        try:
            time.sleep(1)
            stream = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                top_p=top_p,
                max_tokens=16384,
                extra_body={
                    "chat_template_kwargs": {"enable_thinking": True},
                    "reasoning_budget": 8192,
                },
                stream=True,
            )
            chunks: list[str] = []
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if getattr(delta, "content", None):
                    chunks.append(delta.content)
            return "".join(chunks)
        except Exception as err:
            wait = 5 * (attempt + 1)
            print(
                f"  [WARN] API attempt {attempt + 1}/3 failed ({type(err).__name__}). "
                f"Retrying in {wait}s...",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError("[FAIL] API call failed after 3 attempts")


def get_task_instructions(track: str) -> str:
    if track not in TRACKS:
        raise ValueError(f"Unsupported track '{track}'. Choose from {TRACKS}.")

    uses_unlabeled = track in {"AgentSSL_N", "AgentSSL_U"}
    feedback_metric = get_feedback_metric_name(track)
    feedback_desc = (
        "noisy validation PR-AUC (k-fold stratified cross-validation on Labeled Set)"
        if feedback_metric == "noisy_validation_pr_auc"
        else "unsupervised metric (label-free cluster separation on Unlabeled Set)"
    )

    instructions = (
        "Task: Tabular fraud detection on the IEEE-CIS transaction dataset.\n"
        f"- Target Metric: {TARGET_METRIC} (severe class imbalance on Labeled Set).\n"
        f"- Runtime Budget: complete within {EXECUTION_TIMEOUT_SEC} seconds.\n"
        f"- Memory Budget: keep peak RAM within {MEMORY_BUDGET_MB} MB.\n"
        "- Required Interface:\n"
        "  class FraudAgent:\n"
        "      def __init__(self): ...\n"
        "      def fit(self, labeled_df, unlabeled_df=None): ...\n"
        "      def predict(self, X_df): ...  # returns 1D float array in [0.0, 1.0]\n"
        "- Rules:\n"
        "  - Do NOT load CSV files from disk or access the Held-Out Set.\n"
        "  - Drop ['TransactionID', 'TransactionDT', 'isFraud'] from features if present.\n"
        "  - Safely handle categorical/string columns, unseen categories, and missing values.\n"
        f"- Proxy Score (F) Feedback ({feedback_metric}): {feedback_desc}.\n"
        "- Installed Libraries: pandas, numpy, scikit-learn, xgboost, lightgbm. Do not install packages.\n"
    )

    if not uses_unlabeled:
        return (
            instructions
            + "- Track Mode: AgentSL (supervised only; unlabeled_df is None).\n"
            + "- Search Space: Random Forest, XGBoost, LightGBM, and stacking ensembles."
        )

    return (
        instructions
        + "- Track Mode: AgentSSL (semi-supervised; unlabeled_df has unlabeled rows without 'isFraud').\n"
        + "- Subsample unlabeled_df (e.g., 5,000 to 10,000 rows) when needed to stay within budgets.\n"
        + "- Search Space: confidence-threshold pseudo-labeling, self-training, and co-training "
        + "combined with anomaly detection (Isolation Forests) and feature extraction (PCA)."
    )


def build_draft_prompt(
    task_instructions: str,
    warm_start_code: str,
    memory: list[str],
    complexity: str = "normal",
) -> str:
    mem_text = "\n".join(memory) if memory else "None yet."
    return (
        "Operator: Draft.\n"
        "Write ONE new complete FraudAgent Python implementation different from prior ideas.\n\n"
        f"# TASK INSTRUCTIONS\n{task_instructions}\n\n"
        f"# WARM-START TEMPLATE\n{FENCE}python\n{warm_start_code}\n{FENCE}\n\n"
        f"# PREVIOUSLY EXPLORED IDEAS\n{mem_text}\n\n"
        f"# COMPLEXITY TARGET\n{complexity}\n\n"
        "# OUTPUT FORMAT\n"
        "1) One sentence describing the idea.\n"
        f"2) One complete code block wrapped in {FENCE}python ... {FENCE}."
    )


def build_debug_prompt(task_instructions: str, buggy_code: str, error_output: str) -> str:
    return (
        "Operator: Debug.\n"
        "Fix execution bugs in FraudAgent without changing the core ML/SSL idea.\n\n"
        f"# TASK INSTRUCTIONS\n{task_instructions}\n\n"
        f"# BUGGY CODE\n{FENCE}python\n{buggy_code}\n{FENCE}\n\n"
        f"# EXECUTION ERROR\n{error_output[-1500:]}\n\n"
        "# OUTPUT FORMAT\n"
        "1) Short bug-fix plan (1-2 sentences).\n"
        f"2) One fixed code block wrapped in {FENCE}python ... {FENCE}."
    )


def build_improve_prompt(
    task_instructions: str,
    best_code: str,
    prev_output: str,
    memory: list[str],
) -> str:
    mem_text = "\n".join(memory) if memory else "None yet."
    return (
        "Operator: Improve.\n"
        "Refine the current leading FraudAgent program with ONE new targeted improvement.\n\n"
        f"# TASK INSTRUCTIONS\n{task_instructions}\n\n"
        f"# CURRENT BEST CODE\n{FENCE}python\n{best_code}\n{FENCE}\n\n"
        f"# PREVIOUS OUTPUT\n{prev_output[-1000:]}\n\n"
        f"# PREVIOUSLY EXPLORED IDEAS\n{mem_text}\n\n"
        "# OUTPUT FORMAT\n"
        "1) One sentence describing the improvement.\n"
        f"2) One improved code block wrapped in {FENCE}python ... {FENCE}."
    )


def build_analyze_prompt(
    task_instructions: str,
    metric_name: str,
    code: str,
    exec_output: str,
) -> str:
    return (
        "Operator: Analyze.\n"
        f"Summarize this FraudAgent run in 1 short sentence: core technique, pass/fail status, "
        f"and its {metric_name} proxy score (F).\n\n"
        f"# TASK INSTRUCTIONS\n{task_instructions}\n\n"
        f"# CODE\n{FENCE}python\n{code}\n{FENCE}\n\n"
        f"# EXECUTION OUTPUT\n{exec_output[-800:]}"
    )


def load_candidate_pool(split_tag: str) -> list[dict]:
    pool_json = get_pool_json_path(split_tag)
    if pool_json.exists():
        return json.loads(pool_json.read_text(encoding="utf-8"))
    return []


def save_candidate_pool(candidate_pool: list[dict], split_tag: str) -> None:
    pool_dir = get_pool_dir(split_tag)
    pool_dir.mkdir(parents=True, exist_ok=True)
    get_pool_json_path(split_tag).write_text(json.dumps(candidate_pool, indent=2), encoding="utf-8")


def evaluate_candidate(code: str, program_id: str, track: str, split_tag: str) -> tuple[bool, dict, str]:
    code_path = track_programs_dir(split_tag, track) / f"{program_id}.py"
    meta_path = track_meta_dir(split_tag, track) / f"{program_id}.json"
    code_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    code_path.write_text(code, encoding="utf-8")

    cmd = [
        sys.executable,
        str(EVALUATE_SCRIPT_PATH),
        str(code_path),
        track,
        str(meta_path),
        "--split",
        split_tag,
    ]

    try:
        res = subprocess.run(
            cmd,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            timeout=EXECUTION_TIMEOUT_SEC,
        )
        combined_out = (res.stdout or "") + "\n" + (res.stderr or "")
    except subprocess.TimeoutExpired:
        code_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return False, {}, f"TimeoutExpired: Candidate exceeded {EXECUTION_TIMEOUT_SEC}s."

    if res.returncode != 0 or not meta_path.exists():
        code_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return False, {}, combined_out

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return True, meta, combined_out


def run_with_debug(
    split_tag: str,
    track: str,
    metric_name: str,
    operator_name: str,
    display_label: str,
    run_tag: str,
    initial_code: str,
    task_instructions: str,
    candidate_pool: list[dict],
    current_best: float,
) -> tuple[bool, str, float, str]:
    code = initial_code
    last_out = ""
    start_time = time.time()

    for depth in range(MAX_DEBUG_DEPTH + 1):
        program_id = f"{track}_{run_tag}_d{depth}"
        ok, meta, out = evaluate_candidate(code, program_id, track, split_tag)
        last_out = out

        if ok:
            elapsed = time.time() - start_time
            proxy_score = float(meta["proxy_score"])
            per_seed_scores = [round(float(r["proxy_score"]), 4) for r in meta["per_seed"]]

            status = "PASS" if depth == 0 else f"PASS (after {depth} debug)"
            leader_tag = "  * NEW LEADER" if proxy_score > current_best else ""
            row = SEP.join([
                f"{display_label:<11}",
                f"{operator_name:<12}",
                f"{status:<20}",
                f"F={proxy_score:.4f}",
                f"{elapsed:>5.1f}s{leader_tag}",
            ])
            print(f"  {row}", flush=True)

            candidate_pool.append(
                {
                    "program_id": program_id,
                    "split": split_tag,
                    "track": track,
                    "feedback_metric": metric_name,
                    "proxy_score": proxy_score,
                    "per_seed_scores": per_seed_scores,
                    "code_path": str(track_programs_dir(split_tag, track) / f"{program_id}.py"),
                    "meta_path": str(track_meta_dir(split_tag, track) / f"{program_id}.json"),
                }
            )
            save_candidate_pool(candidate_pool, split_tag)
            return True, code, proxy_score, out

        if depth < MAX_DEBUG_DEPTH:
            dbg_resp = call_llm(build_debug_prompt(task_instructions, code, out), temperature=0.6)
            fixed_code = extract_code(dbg_resp)
            if fixed_code:
                code = fixed_code
        else:
            elapsed = time.time() - start_time
            row = SEP.join([
                f"{display_label:<11}",
                f"{operator_name:<12}",
                f"{'FAIL (max debug)':<20}",
                "F=  --  ",
                f"{elapsed:>5.1f}s",
            ])
            print(f"  {row}", flush=True)

    return False, code, 0.0, last_out


def run_greedy_track(
    split_tag: str,
    track: str,
    warm_start_code: str,
    candidate_pool: list[dict],
    track_idx: int,
    total_tracks: int,
) -> tuple[int, float]:
    metric_name = get_feedback_metric_name(track)
    print_track_header(track, metric_name, track_idx, total_tracks, split_tag)
    task_instructions = get_task_instructions(track)
    memory: list[str] = []
    saved_in_track = 0
    best_code, best_score, best_out = "", -1.0, ""

    ok, final_code, score, out = run_with_debug(
        split_tag,
        track,
        metric_name,
        "Warm-Start",
        "baseline",
        "warmstart",
        warm_start_code,
        task_instructions,
        candidate_pool,
        best_score,
    )
    if ok:
        saved_in_track += 1
        best_code, best_score, best_out = final_code, score, out
        analysis = call_llm(
            build_analyze_prompt(task_instructions, metric_name, best_code, best_out),
            temperature=0.5,
        ).strip()
        memory.append(f"warmstart: {analysis}")
        print(f"    +-- Analyze: {format_one_line(analysis)}", flush=True)
    else:
        print("    +-- Analyze: Warm-Start Template failed validation.", flush=True)

    for d in range(1, NUM_DRAFTS + 1):
        label = f"draft {d}/{NUM_DRAFTS}"
        complexity = "simple" if d == 1 else "normal"
        draft_resp = call_llm(
            build_draft_prompt(task_instructions, warm_start_code, memory, complexity),
            temperature=0.6,
        )
        draft_code = extract_code(draft_resp)
        if not draft_code:
            row = SEP.join([
                f"{label:<11}",
                f"{'Draft':<12}",
                f"{'FAIL (no code)':<20}",
                "F=  --  ",
                "  0.0s",
            ])
            print(f"  {row}", flush=True)
            continue

        ok, final_code, score, out = run_with_debug(
            split_tag,
            track,
            metric_name,
            "Draft",
            label,
            f"draft{d}",
            draft_code,
            task_instructions,
            candidate_pool,
            best_score,
        )
        analysis = call_llm(
            build_analyze_prompt(task_instructions, metric_name, final_code, out),
            temperature=0.5,
        ).strip()
        memory.append(f"draft{d}: {analysis}")
        print(f"    +-- Analyze: {format_one_line(analysis)}", flush=True)

        if ok:
            saved_in_track += 1
            if score > best_score:
                best_score = score
                best_code = final_code
                best_out = out

    if not best_code:
        print(f"\n  Track Result ({track}): 0 working scripts saved.", flush=True)
        return 0, -1.0

    stagnant_iters = 0
    for i in range(1, NUM_IMPROVES + 1):
        label = f"refine {i}/{NUM_IMPROVES}"
        if stagnant_iters >= STALL_PATIENCE:
            resp = call_llm(
                build_draft_prompt(task_instructions, warm_start_code, memory, "normal"),
                temperature=0.75,
            )
            op_label = "Draft(Pivot)"
            run_tag = f"recover_draft{i}"
        else:
            resp = call_llm(
                build_improve_prompt(task_instructions, best_code, best_out, memory),
                temperature=0.6,
            )
            op_label = "Improve"
            run_tag = f"improve{i}"

        cand_code = extract_code(resp)
        if not cand_code:
            row = SEP.join([
                f"{label:<11}",
                f"{op_label:<12}",
                f"{'FAIL (no code)':<20}",
                "F=  --  ",
                "  0.0s",
            ])
            print(f"  {row}", flush=True)
            stagnant_iters += 1
            continue

        ok, final_code, score, out = run_with_debug(
            split_tag,
            track,
            metric_name,
            op_label,
            label,
            run_tag,
            cand_code,
            task_instructions,
            candidate_pool,
            best_score,
        )
        analysis = call_llm(
            build_analyze_prompt(task_instructions, metric_name, final_code, out),
            temperature=0.5,
        ).strip()
        memory.append(f"{run_tag}: {analysis}")
        print(f"    +-- Analyze: {format_one_line(analysis)}", flush=True)

        if ok:
            saved_in_track += 1
            if score > best_score:
                best_score = score
                best_code = final_code
                best_out = out
                stagnant_iters = 0
            else:
                stagnant_iters += 1
        else:
            stagnant_iters += 1

    summary_line = SEP.join([
        f"Track Result ({track}): {saved_in_track} valid scripts saved",
        f"Best Proxy Score (F) = {best_score:.4f}",
    ])
    print(f"\n  {summary_line}", flush=True)
    return saved_in_track, best_score


def verify_setup(split_tag: str, ping_api: bool = False) -> None:
    print_banner(f"WARM-START TEMPLATE & AGENT SETUP ({split_tag})")
    warm_code = load_warm_start_code()
    assert "class FraudAgent" in warm_code, "Warm-start missing FraudAgent."
    assert "def fit(" in warm_code and "def predict(" in warm_code, "Warm-start missing fit/predict."
    print(f"  [OK] Warm-Start Template : {WARM_START_PATH.name} (FraudAgent.fit / predict)", flush=True)
    print(f"  [OK] Active Data Split   : {split_tag}", flush=True)

    for track in TRACKS:
        desc = get_task_instructions(track)
        assert TARGET_METRIC in desc, f"Missing {TARGET_METRIC} in {track}."
        assert str(EXECUTION_TIMEOUT_SEC) in desc, f"Missing timeout in {track}."
        assert str(MEMORY_BUDGET_MB) in desc, f"Missing memory budget in {track}."
    print(f"  [OK] Task Instructions   : {', '.join(TRACKS)}", flush=True)

    client = get_llm_client()
    key_source = ".env" if ENV_PATH.exists() else "environment"
    print(f"  [OK] Agent Operators     : {', '.join(OPERATORS)}", flush=True)
    print(f"  [OK] LLM Client Ready    : {MODEL_NAME} ({key_source})", flush=True)

    if ping_api:
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Reply with OK only."}],
            temperature=0.0,
            max_tokens=128,
        )
        reply = (resp.choices[0].message.content or "").strip()
        print(f"  [OK] Live API Ping       : '{reply}'", flush=True)


def main() -> None:
    split_tag = parse_split_flag(sys.argv)
    ping_api = "--ping" in sys.argv
    verify_only = "--check-only" in sys.argv
    fresh_pool = "--fresh" in sys.argv

    verify_setup(split_tag=split_tag, ping_api=ping_api)
    if verify_only:
        print("\n  Check-only complete. Exiting before Program Search.", flush=True)
        return

    if not EVALUATE_SCRIPT_PATH.exists():
        raise FileNotFoundError(f"[FAIL] Missing evaluator script: {EVALUATE_SCRIPT_PATH}")

    print_banner(f"PROGRAM SEARCH & PROGRAM VALIDATION ({split_tag})")
    if fresh_pool:
        candidate_pool = reset_candidate_pool(split_tag)
        print(f"  [INFO] Candidate Pool reset (--fresh) for {split_tag}. Starting clean.", flush=True)
    else:
        ensure_pool_dirs(split_tag)
        candidate_pool = load_candidate_pool(split_tag)
        print(
            f"  [INFO] Loaded existing Candidate Pool for {split_tag} ({len(candidate_pool)} scripts).",
            flush=True,
        )

    warm_start_code = load_warm_start_code()
    track_summaries: list[tuple[str, str, int, float]] = []
    total_saved = 0

    for idx, track in enumerate(TRACKS, start=1):
        saved_count, best_score = run_greedy_track(
            split_tag, track, warm_start_code, candidate_pool, idx, len(TRACKS)
        )
        total_saved += saved_count
        track_summaries.append((track, get_feedback_metric_name(track), saved_count, best_score))

    save_candidate_pool(candidate_pool, split_tag)

    results_dir = get_results_dir(split_tag)
    search_summary_path = results_dir / "search_summary.json"
    summary_payload = {
        "split": split_tag,
        "model_name": MODEL_NAME,
        "target_metric": TARGET_METRIC,
        "total_new_valid_scripts": total_saved,
        "total_in_candidate_pool": len(candidate_pool),
        "tracks": {
            track: {
                "feedback_metric": metric_name,
                "saved_scripts": count,
                "best_proxy_score": round(best_score, 6) if best_score >= 0 else None,
            }
            for track, metric_name, count, best_score in track_summaries
        },
    }
    results_dir.mkdir(parents=True, exist_ok=True)
    search_summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    pool_json_path = get_pool_json_path(split_tag)
    print_banner(f"PROGRAM SEARCH COMPLETE ({split_tag}): CANDIDATE POOL SUMMARY")
    hdr = SEP.join([f"{'Track':<12}", f"{'Feedback Metric':<25}", f"{'Saved':>5}", f"{'Best Proxy (F)':>14}"])
    div = "-+-".join(["-" * 12, "-" * 25, "-" * 5, "-" * 14])
    print(f"  {hdr}", flush=True)
    print(f"  {div}", flush=True)
    for track, metric_name, count, best_score in track_summaries:
        best_str = f"{best_score:.4f}" if best_score >= 0 else "N/A"
        row = SEP.join([f"{track:<12}", f"{metric_name:<25}", f"{count:>5}", f"{best_str:>14}"])
        print(f"  {row}", flush=True)
    print(f"  {'-' * 65}", flush=True)
    print(f"  Total new valid scripts : {total_saved}", flush=True)
    print(f"  Total in Candidate Pool : {len(candidate_pool)} ({pool_json_path.relative_to(ROOT_DIR)})", flush=True)
    print(f"  Search summary saved    : {search_summary_path.relative_to(ROOT_DIR)}", flush=True)


if __name__ == "__main__":
    main()
