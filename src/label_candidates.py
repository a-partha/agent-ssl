from __future__ import annotations

import ast
from collections import defaultdict
import json
from pathlib import Path
import re

ROOT_DIR = Path(__file__).resolve().parent.parent
POOL_ROOT = ROOT_DIR / "candidate_pool"
SPLITS = ["pct_1", "pct_10"]
MAX_LABEL_LEN = 55

MODEL_CLASSES: dict[str, tuple[str, str]] = {
    "LGBMClassifier": ("LightGBM", "LGBM"),
    "XGBClassifier": ("XGBoost", "XGB"),
    "CatBoostClassifier": ("CatBoost", "Cat"),
    "RandomForestClassifier": ("Random Forest", "RF"),
    "ExtraTreesClassifier": ("Extra Trees", "ET"),
    "HistGradientBoostingClassifier": ("HistGB", "HistGB"),
    "GradientBoostingClassifier": ("GBDT", "GBDT"),
    "LogisticRegression": ("LogReg", "LogReg"),
    "MLPClassifier": ("MLP", "MLP"),
}

TRAIN_API_MAP: dict[str, str] = {
    "lgb": "LGBMClassifier",
    "lightgbm": "LGBMClassifier",
    "xgb": "XGBClassifier",
    "xgboost": "XGBClassifier",
}

COMPACT_TECH_MAP: dict[str, str] = {
    "Ordinal Enc": "Ord",
    "Label Enc": "Lbl",
    "Target Enc": "Tgt",
    "One-Hot": "OHE",
    "Freq Enc": "Freq",
    "Native Cat": "Cat",
    "Numeric Only": "Num",
    "Cat/Num": "CatNum",
    "WOE Enc": "WOE",
    "Hash Enc": "Hash",
    "IsoForest": "IF",
    "Isolation Forest": "IF",
    "Pseudo-Label": "Pseudo",
    "Co-Train": "CoTrain",
    "Self-Train": "SelfTrain",
    "Label Spread": "LblSpread",
}

KW_SHORT_MAP: dict[str, str] = {
    "n_estimators": "trees",
    "num_boost_round": "trees",
    "max_depth": "d",
    "num_leaves": "lv",
    "learning_rate": "lr",
    "colsample_bytree": "col",
    "colsample_bylevel": "col-lvl",
    "subsample": "sub",
    "min_child_weight": "mcw",
    "min_child_samples": "mcs",
    "min_samples_leaf": "msl",
    "min_samples_split": "mss",
    "reg_alpha": "L1",
    "reg_lambda": "L2",
    "max_bin": "bin",
    "max_features": "mf",
    "max_iter": "iter",
    "max_samples": "ms",
    "contamination": "cont",
    "n_components": "nc",
    "scale_pos_weight": "spw",
    "class_weight": "cw",
    "early_stopping_rounds": "early-stop",
    "gamma": "gam",
    "C": "C",
}

BOILERPLATE_KWS = {
    "random_state", "seed", "n_jobs", "verbose", "verbosity", "silent",
    "eval_metric", "handle_unknown", "unknown_value", "errors", "inplace",
    "axis", "ignore_index", "dtype", "copy", "replace", "ascending", "drop",
}

PARAM_ORDER = [
    "pseudo_thr", "if_align", "ul_sample", "if_role", "if_cont", "if_src",
    "n_estimators", "max_depth", "num_leaves", "lr", "weighting", "colsample",
    "subsample", "min_child", "reg_l1", "reg_l2", "k_smooth", "pca_comp",
    "max_iter", "c_param", "max_features", "if_trees", "if_sub", "q_cut",
    "agg_feat", "miss_flag", "log1p", "freq_feat", "ratio_feat",
]

ABSENT_LABELS = {
    "weighting": "unweighted",
    "ul_sample": "full UL",
    "if_cont": "cont=auto",
    "if_trees": "IF=100t",
}


def resolve_code_path(entry: dict, split_tag: str) -> Path | None:
    candidates = [
        POOL_ROOT / split_tag / entry["track"] / "programs" / f"{entry['program_id']}.py",
        Path(entry.get("code_path", "")),
        ROOT_DIR / entry.get("code_path", ""),
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def safe_unparse(node: ast.AST | None) -> str:
    if node is None:
        return ""
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def get_call_name(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def resolve_model_key(call: ast.Call) -> str | None:
    name = get_call_name(call)
    if name in MODEL_CLASSES:
        return name
    if (
        isinstance(call.func, ast.Attribute)
        and call.func.attr == "train"
        and isinstance(call.func.value, ast.Name)
    ):
        return TRAIN_API_MAP.get(call.func.value.id)
    return None


def extract_literal(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return str(node.value)
        if isinstance(node.value, float):
            return f"{node.value:g}"
        if isinstance(node.value, (int, str)):
            return str(node.value)
        if node.value is None:
            return "None"
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
    ):
        return f"-{node.operand.value:g}"
    return None


def extract_dim_n(node: ast.AST | None) -> str | None:
    lit = extract_literal(node)
    if lit is not None:
        return lit
    if isinstance(node, ast.Call) and get_call_name(node) == "min":
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int) and not isinstance(arg.value, bool):
                return str(arg.value)
    return None


def extract_fraud_agent(raw_code: str) -> tuple[ast.ClassDef | None, str]:
    try:
        tree = ast.parse(raw_code)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == "FraudAgent":
                seg = ast.get_source_segment(raw_code, node) or raw_code
                return node, seg
    except SyntaxError:
        pass
    return None, raw_code


def normalize_ast_sig(class_node: ast.ClassDef | None, src: str) -> str:
    if class_node is None:
        return re.sub(r"\s+", " ", src).strip()
    return ast.dump(class_node, include_attributes=False)


def get_method_node(class_node: ast.ClassDef | None, name: str) -> ast.FunctionDef | None:
    if class_node is None:
        return None
    for node in class_node.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def sorted_calls(root: ast.AST | None) -> list[ast.Call]:
    if root is None:
        return []
    calls = [n for n in ast.walk(root) if isinstance(n, ast.Call)]
    return sorted(calls, key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))


def detect_models(class_node: ast.ClassDef | None, src: str) -> tuple[list[str], str]:
    seen: list[str] = []
    ensemble_suffix = ""
    if class_node is not None:
        for call in sorted_calls(class_node):
            cname = get_call_name(call)
            if cname == "StackingClassifier":
                ensemble_suffix = " Stack"
            elif cname == "VotingClassifier" and not ensemble_suffix:
                ensemble_suffix = " Vote"
            mkey = resolve_model_key(call)
            if mkey and mkey not in seen:
                seen.append(mkey)
    else:
        for mkey in MODEL_CLASSES:
            if re.search(rf"\b{mkey}\b", src) and mkey not in seen:
                seen.append(mkey)
    return seen, ensemble_suffix


def detect_encodings(src: str) -> tuple[list[str], list[str]]:
    encs: list[str] = []
    if re.search(
        r"(TargetEncoder|target_enc|cat_means|enc_maps|global_fraud_rate|global_rate|"
        r"LeaveOneOutEncoder|CatBoostEncoder|JamesSteinEncoder|MEstimateEncoder|"
        r"groupby\([^)]*\)\s*\[\s*['\"]isFraud['\"]\s*\])",
        src,
    ):
        encs.append("Target Enc")
    if re.search(r"\bWOEEncoder\b", src):
        encs.append("WOE Enc")
    if re.search(r"\b(OneHotEncoder|get_dummies|BinaryEncoder|BaseNEncoder)\b", src):
        encs.append("One-Hot")
    if re.search(r"\b(HashingEncoder|FeatureHasher|DictVectorizer)\b|hash_pandas_object", src):
        encs.append("Hash Enc")
    if re.search(r"\bOrdinalEncoder\b", src):
        encs.append("Ordinal Enc")
    if re.search(
        r"\b(LabelEncoder|factorize)\b|\.cat\.codes\b|"
        r"np\.unique\([^)]*return_inverse\s*=\s*True|"
        r"enumerate\([^)]*(?:unique|dropna)",
        src,
    ):
        encs.append("Label Enc")
    if re.search(
        r"(freq_enc|frequency_enc|CountEncoder|value_counts\([^)]*\)\.to_dict|"
        r"\.map\([^)]*value_counts|groupby\([^)]+\)\.(?:size|count)\(\)|"
        r"groupby\([^)]+\)(?:\[[^\]]+\])?\.transform\(\s*['\"]count['\"])",
        src,
    ):
        encs.append("Freq Enc")
    if re.search(
        r"(categorical_feature\s*=|enable_categorical\s*=\s*True|"
        r"astype\s*\(\s*['\"]category['\"]\s*\)(?!\s*\.cat\.codes)|"
        r"\bpd\.Categorical\s*\([^)]*\)(?!\s*\.codes))",
        src,
    ):
        encs.append("Native Cat")

    if not encs and re.search(
        r"(select_dtypes\s*\(|is_numeric_dtype|"
        r"np\.issubdtype\([^)]*np\.number|"
        r"dtype\s*[!=]=\s*['\"]object['\"]|"
        r"pd\.to_numeric\s*\([^)]*errors\s*=\s*['\"]coerce['\"]|"
        r"drop\s*\([^)]*cat_cols)",
        src,
    ):
        encs.append("Numeric Only")

    if not encs:
        has_cat = bool(re.search(r"cat_cols|CategoricalDtype|_is_categorical", src))
        has_num = bool(re.search(r"num_cols|numeric", src, re.I))
        if has_cat and has_num:
            encs.append("Cat/Num")
        elif has_cat or has_num or re.search(r"self\.encoder\b", src):
            encs.append("Numeric Only")

    dim_red: list[str] = []
    if re.search(r"\bPCA\s*\(", src):
        dim_red.append("PCA")
    if re.search(r"\bTruncatedSVD\s*\(", src):
        dim_red.append("SVD")
    if re.search(r"\bFastICA\s*\(", src):
        dim_red.append("ICA")

    return encs, dim_red


def extract_enc_clues(src: str, limit: int = 4) -> list[str]:
    pat = re.compile(
        r"(select_dtypes|dtype|cat_cols|num_cols|encoder|factorize|"
        r"to_numeric|categorical|unique|drop\(|get_dummies|value_counts|\.map\()",
        re.I,
    )
    hits: list[str] = []
    for line in src.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and pat.search(stripped):
            hits.append(stripped[:110])
            if len(hits) >= limit:
                break
    return hits


def fit_uses_pseudo_label(fit_node: ast.FunctionDef | None, fit_src: str) -> bool:
    if re.search(
        r"(pseudo|ul_probs|additional_X|y_pseudo|high_conf|conf_mask|self_train|y_combined|X_combined)",
        fit_src,
        re.I,
    ):
        return True
    if fit_node is None:
        return False
    for node in ast.walk(fit_node):
        if isinstance(node, ast.If) and "unlabeled" in safe_unparse(node.test).lower():
            body_src = "\n".join(safe_unparse(s) for s in node.body)
            if re.search(r"\.predict(?:_proba)?\s*\(", body_src) and re.search(
                r"(concatenate|hstack|vstack|append|\bconcat\b)", body_src
            ):
                return True
    return False


def detect_ssl_layers(fit_node: ast.FunctionDef | None, src: str, track: str) -> list[str]:
    layers: list[str] = []
    fit_src = safe_unparse(fit_node) if fit_node is not None else src
    if re.search(r"(co_train|cotrain|co-train)", src, re.I):
        layers.append("Co-Train")
    if re.search(r"\bSelfTrainingClassifier\b", src):
        layers.append("Self-Train")
    if re.search(r"\bIsolationForest\b", src):
        layers.append("Isolation Forest")
    if re.search(r"\bOneClassSVM\b", src):
        layers.append("OC-SVM")
    if re.search(r"\bLocalOutlierFactor\b", src):
        layers.append("LOF")
    if re.search(r"\bGaussianMixture\b", src):
        layers.append("GMM")
    if re.search(r"\b(LabelSpreading|LabelPropagation)\b", src):
        layers.append("Label Spread")
    if track.startswith("AgentSSL") and fit_uses_pseudo_label(fit_node, fit_src):
        layers.append("Pseudo-Label")
    if len(layers) >= 2:
        layers = ["IsoForest" if x == "Isolation Forest" else x for x in layers]
    return layers


def _scan_fixed_thr_in_node(root: ast.AST, in_astype: bool = False) -> str | None:
    if isinstance(root, ast.Call) and get_call_name(root) == "astype":
        return None
    if isinstance(root, ast.Compare) and len(root.ops) == 1 and len(root.comparators) == 1:
        op, comp = root.ops[0], root.comparators[0]
        if (
            isinstance(op, (ast.Gt, ast.GtE))
            and isinstance(comp, ast.Constant)
            and isinstance(comp.value, (int, float))
            and not isinstance(comp.value, bool)
        ):
            val = float(comp.value)
            left_s = safe_unparse(root.left).lower()
            is_sub_half = isinstance(root.left, ast.Subscript) and val == 0.5
            if (
                not in_astype
                and not is_sub_half
                and 0.5 <= val < 1.0
                and re.search(r"(prob|pred|conf|ul_|p_)", left_s)
                and not re.search(r"(if_score|iforest|iso_score|anomaly)", left_s)
            ):
                sym = ">=" if isinstance(op, ast.GtE) else ">"
                return f"p{sym}{val:g}"
    for child in ast.iter_child_nodes(root):
        found = _scan_fixed_thr_in_node(child, in_astype=in_astype)
        if found:
            return found
    return None


def _scan_thr_assign(nodes: list[ast.stmt]) -> str | None:
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                tgt = safe_unparse(node.targets[0]).lower()
                if re.fullmatch(r"(?:pseudo_|conf_|fraud_)?(?:thresh|threshold|thr)", tgt):
                    if (
                        isinstance(node.value, ast.Constant)
                        and isinstance(node.value.value, (int, float))
                        and not isinstance(node.value.value, bool)
                    ):
                        val = float(node.value.value)
                        if 0.5 <= val < 1.0:
                            return f"p>{val:g}"
    return None


def extract_pseudo_and_quantile(
    class_node: ast.ClassDef | None,
    fit_node: ast.FunctionDef | None,
    track: str,
) -> tuple[str | None, str | None]:
    if fit_node is None:
        return None, None
    fit_src = safe_unparse(fit_node)
    uses_ul = track.startswith("AgentSSL") and ("unlabeled" in fit_src.lower())

    q_cut: str | None = None
    m_q = re.search(r"quantile\([^,]+,\s*(0\.\d+)\)", fit_src)
    if m_q:
        q_cut = f"q={float(m_q.group(1)):g}"
    if not uses_ul:
        return None, q_cut

    m_opt = re.search(r"self\.(_optimize_\w*thresh\w*)\s*\(", fit_src, re.I)
    if m_opt:
        helper = get_method_node(class_node, m_opt.group(1))
        h_src = safe_unparse(helper) if helper is not None else fit_src
        if re.search(r"(if_score|if_align|consistency)", h_src, re.I):
            return "IF-tuned", q_cut
        if re.search(r"(best_f1|precision_score|recall_score|\bf1\b)", h_src, re.I):
            return "F1-tuned", q_cut
        return "tuned", q_cut

    if re.search(r"\b(?:linspace|arange)\s*\(", fit_src) and re.search(r"(thresh|thr)", fit_src, re.I):
        if re.search(r"(best_f1|precision_score|recall_score|\bf1\b)", fit_src, re.I):
            return "F1-tuned", q_cut
        if re.search(r"(if_score|if_align|consistency)", fit_src, re.I):
            return "IF-tuned", q_cut
        if re.search(r"(average_precision|pr_auc)", fit_src, re.I):
            return "PR-tuned", q_cut
        if re.search(r"\bbest_thresh\w*\b", fit_src, re.I):
            return "tuned", q_cut

    m_pf = re.search(r"fraud_thresh\s*=\s*(?:np\.)?percentile\(\s*[^,]+,\s*(\d+(?:\.\d+)?)\s*\)", fit_src)
    m_pn = re.search(r"normal_thresh\s*=\s*(?:np\.)?percentile\(\s*[^,]+,\s*(\d+(?:\.\d+)?)\s*\)", fit_src)
    if m_pf and m_pn:
        return f"p{float(m_pf.group(1)):g}/p{float(m_pn.group(1)):g}", q_cut

    p_matches = re.findall(r"(?:np\.)?percentile\(\s*\w*(?:prob|pred)\w*\s*,\s*(\d+(?:\.\d+)?)\s*\)", fit_src, re.I)
    if p_matches:
        vals = sorted({float(v) for v in p_matches}, reverse=True)
        return (f"p{vals[0]:g}/p{vals[1]:g}" if len(vals) >= 2 else f"p{vals[0]:g}"), q_cut

    for node in ast.walk(fit_node):
        if isinstance(node, ast.If) and "unlabeled" in safe_unparse(node.test).lower():
            assigned = _scan_thr_assign(node.body)
            if assigned:
                return assigned, q_cut

    for node in ast.walk(fit_node):
        if isinstance(node, ast.If) and "unlabeled" in safe_unparse(node.test).lower():
            for stmt in node.body:
                found = _scan_fixed_thr_in_node(stmt)
                if found:
                    return found, q_cut

    if fit_uses_pseudo_label(fit_node, fit_src):
        assigned = _scan_thr_assign(fit_node.body)
        if assigned:
            return assigned, q_cut

    return None, q_cut


def extract_ul_sample(fit_node: ast.FunctionDef | None) -> str | None:
    if fit_node is None:
        return None
    fit_src = safe_unparse(fit_node)
    m = re.search(r"(?:min\(\s*(\d+)\s*,\s*len\(unlabeled|unlabeled_df\.sample\(\s*n\s*=\s*(\d+))", fit_src)
    if not m:
        return None
    n = int(m.group(1) or m.group(2))
    if n >= 1000:
        return f"{n // 1000}k UL" if n % 1000 == 0 else f"{n / 1000:.1f}k UL"
    return f"{n} UL"


def extract_params(
    class_node: ast.ClassDef | None,
    src: str,
    track: str,
    is_ensemble: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    params: dict[str, str] = {}
    fallback: dict[str, str] = {}
    fit_node = get_method_node(class_node, "fit")
    fit_src = safe_unparse(fit_node) if fit_node is not None else src

    pseudo_thr, q_cut = extract_pseudo_and_quantile(class_node, fit_node, track)
    if pseudo_thr:
        params["pseudo_thr"] = pseudo_thr
    if q_cut:
        params["q_cut"] = q_cut

    ul_sample = extract_ul_sample(fit_node)
    if ul_sample:
        params["ul_sample"] = ul_sample

    has_spw = False
    has_balanced = False
    other_cw: str | None = None
    primary_clf_captured = False

    for call in sorted_calls(class_node):
        cname = get_call_name(call)
        mkey = resolve_model_key(call)

        if mkey is not None:
            short = MODEL_CLASSES[mkey][1]
            kw_map: dict[str, str] = {}
            for kw in call.keywords:
                if not kw.arg or kw.arg in BOILERPLATE_KWS:
                    continue
                if kw.arg == "scale_pos_weight":
                    has_spw = True
                val = extract_literal(kw.value)
                if kw.arg == "class_weight" and val is not None:
                    if val == "balanced":
                        has_balanced = True
                    else:
                        other_cw = f"cw={val}"
                if val is not None:
                    kw_map[kw.arg] = val

            if not primary_clf_captured:
                primary_clf_captured = True
                if "n_estimators" in kw_map:
                    params["n_estimators"] = f"{kw_map['n_estimators']} trees"
                elif "num_boost_round" in kw_map:
                    params["n_estimators"] = f"{kw_map['num_boost_round']} trees"
                if "max_depth" in kw_map:
                    params["max_depth"] = f"d={kw_map['max_depth']}"
                if "num_leaves" in kw_map:
                    params["num_leaves"] = f"{kw_map['num_leaves']} lv"
                if "learning_rate" in kw_map:
                    params["lr"] = f"lr={kw_map['learning_rate']}"
                if "colsample_bytree" in kw_map:
                    params["colsample"] = f"col={kw_map['colsample_bytree']}"
                if "subsample" in kw_map:
                    params["subsample"] = f"sub={kw_map['subsample']}"
                if "min_child_weight" in kw_map:
                    params["min_child"] = f"mcw={kw_map['min_child_weight']}"
                elif "min_child_samples" in kw_map:
                    params["min_child"] = f"mcs={kw_map['min_child_samples']}"
                if "reg_alpha" in kw_map:
                    params["reg_l1"] = f"L1={kw_map['reg_alpha']}"
                if "reg_lambda" in kw_map:
                    params["reg_l2"] = f"L2={kw_map['reg_lambda']}"
                if "max_iter" in kw_map:
                    params["max_iter"] = f"{kw_map['max_iter']} iter"
                if "C" in kw_map:
                    params["c_param"] = f"C={kw_map['C']}"
                if "max_features" in kw_map:
                    params["max_features"] = f"mf={kw_map['max_features']}"

            for k, v in kw_map.items():
                k_short = KW_SHORT_MAP.get(k, k)
                label_val = f"{short}:{k_short}={v}" if is_ensemble else f"{k_short}={v}"
                fallback.setdefault(f"{short}.{k}", label_val)

        elif cname == "IsolationForest":
            for kw in call.keywords:
                if not kw.arg or kw.arg in BOILERPLATE_KWS:
                    continue
                val = extract_literal(kw.value)
                if val is None:
                    continue
                if kw.arg == "contamination" and val != "auto":
                    params.setdefault("if_cont", f"cont={val}")
                elif kw.arg == "n_estimators" and val != "100":
                    params.setdefault("if_trees", f"IF={val}t")
                elif kw.arg == "max_samples":
                    params.setdefault("if_sub", f"IF-ms={val}")
                elif kw.arg not in {"contamination", "n_estimators"}:
                    k_short = KW_SHORT_MAP.get(kw.arg, kw.arg)
                    fallback.setdefault(f"IF.{kw.arg}", f"IF:{k_short}={val}")

        elif cname in {"PCA", "TruncatedSVD", "FastICA"}:
            tag = {"PCA": "pca", "TruncatedSVD": "svd", "FastICA": "ica"}[cname]
            for kw in call.keywords:
                if kw.arg == "n_components":
                    val = extract_dim_n(kw.value)
                    if val is not None:
                        params.setdefault("pca_comp", f"{tag}={val}")

    if class_node is not None:
        for node in ast.walk(class_node):
            if not isinstance(node, ast.Dict):
                continue
            for k_node, v_node in zip(node.keys, node.values):
                if not (isinstance(k_node, ast.Constant) and isinstance(k_node.value, str)):
                    continue
                k = k_node.value
                val = extract_literal(v_node)
                if k == "scale_pos_weight":
                    has_spw = True
                    if val is not None:
                        fallback.setdefault("dict.spw", f"spw={val}")
                    continue
                if k == "class_weight" and val is not None:
                    if val == "balanced":
                        has_balanced = True
                    else:
                        other_cw = f"cw={val}"
                    continue
                if val is None:
                    continue
                if k == "num_leaves":
                    params.setdefault("num_leaves", f"{val} lv")
                elif k == "max_depth":
                    params.setdefault("max_depth", f"d={val}")
                elif k == "learning_rate":
                    params.setdefault("lr", f"lr={val}")
                elif k == "colsample_bytree":
                    params.setdefault("colsample", f"col={val}")
                elif k == "subsample":
                    params.setdefault("subsample", f"sub={val}")
                elif k in KW_SHORT_MAP:
                    fallback.setdefault(f"dict.{k}", f"{KW_SHORT_MAP[k]}={val}")

    if has_spw and has_balanced:
        params["weighting"] = "bal+pos-wt"
    elif has_spw:
        params["weighting"] = "pos-wt"
    elif has_balanced:
        params["weighting"] = "balanced"
    elif other_cw is not None:
        params["weighting"] = other_cw

    if "IsolationForest" in src:
        if re.search(r"(hstack|column_stack|np\.c_|anomaly_score|iso_score|if_score)", fit_src):
            params["if_role"] = "IF-feat"
        elif re.search(r"(fit_predict|==\s*1|!=\s*-1)", fit_src):
            params["if_role"] = "IF-filter"
        elif re.search(r"(decision_function|score_samples)", fit_src):
            params["if_role"] = "IF-score"

        params["if_src"] = "IF-UL" if re.search(r"\.fit\([^)]*unlabeled|ul_.*fit|fit\([^)]*ul_", fit_src) else "IF-L"

        if_pcts = re.findall(r"(?:np\.)?percentile\(\s*\w*if\w*score\w*\s*,\s*(\d+(?:\.\d+)?)\s*\)", fit_src, re.I)
        if if_pcts:
            vals = sorted({float(v) for v in if_pcts})
            params["if_align"] = f"p{vals[0]:g}/p{vals[1]:g} IF" if len(vals) >= 2 else f"p{vals[0]:g} IF"
        elif re.search(r"(if_scores_norm|if_scores\s*-\s*if_scores\.min\(\))", fit_src, re.I):
            params["if_align"] = "min-max IF"

    m_k = re.search(r"\b(?:k|prior|smoothing|smooth)\s*=\s*(\d+(?:\.\d+)?)", fit_src)
    if m_k:
        params["k_smooth"] = f"smooth={m_k.group(1)}"

    if re.search(r"groupby\([^)]+\)(?:\[[^\]]+\])?\.(?:agg|mean|std|count|nunique|sum)", fit_src):
        if not re.search(r"groupby\([^)]*\)\s*\[\s*['\"]isFraud['\"]\s*\]", fit_src) or len(re.findall(r"groupby\(", fit_src)) >= 2:
            params["agg_feat"] = "agg"
    if re.search(r"(isna|isnull)\s*\(\s*\)\.(?:sum|astype)|add_indicator\s*=\s*True", fit_src):
        params["miss_flag"] = "miss-flag"
    if re.search(r"np\.sign\s*\([^)]+\)\s*\*\s*np\.log1p\s*\(", src):
        params["log1p"] = "signed log1p"
    elif re.search(r"\blog1p\s*\(", src):
        params["log1p"] = "log1p"
    if re.search(r"\.map\([^)]*value_counts|freq_enc|frequency_enc", src):
        params["freq_feat"] = "freq"
    if re.search(r"(ratio|_diff\b|interaction)", src, re.I):
        params["ratio_feat"] = "ratios"

    return params, fallback


def format_encodings_full(encs: list[str]) -> str:
    if len(encs) == 1:
        return encs[0]
    short_encs = [e.replace(" Enc", "") for e in encs[:2]]
    if any(e.endswith(" Enc") for e in encs[:2]):
        return f"{' + '.join(short_encs)} Enc"
    return " + ".join(short_encs)


def build_base_label(
    class_node: ast.ClassDef | None,
    src: str,
    program_id: str,
    track: str,
) -> tuple[str, bool, bool]:
    model_keys, ensemble_suffix = detect_models(class_node, src)
    is_ensemble = len(model_keys) >= 2
    encs, dim_red = detect_encodings(src)
    fit_node = get_method_node(class_node, "fit")
    ssl_layers = detect_ssl_layers(fit_node, src, track)

    total_parts = len(encs) + len(dim_red) + len(ssl_layers)
    use_compact = total_parts >= 3

    if not model_keys:
        model_str = f"Custom Model{ensemble_suffix}"
    elif len(model_keys) == 1:
        name = MODEL_CLASSES[model_keys[0]][1] if use_compact else MODEL_CLASSES[model_keys[0]][0]
        model_str = f"{name}{ensemble_suffix}"
    else:
        shorts = [MODEL_CLASSES[k][1] for k in model_keys]
        sep = "+" if (use_compact or len(shorts) >= 3) else " + "
        model_str = f"{sep.join(shorts)}{ensemble_suffix}" if len(shorts) <= 4 else f"{sep.join(shorts[:3])} +{len(shorts) - 3}{ensemble_suffix}"

    if use_compact:
        segments = [model_str]
        if encs:
            segments.append("+".join(COMPACT_TECH_MAP.get(e, e) for e in encs[:2]))
        pipeline = [COMPACT_TECH_MAP.get(x, x) for x in dim_red + ssl_layers]
        if pipeline:
            segments.append("+".join(pipeline))
        label = " · ".join(segments)
    else:
        tech_parts = ([format_encodings_full(encs)] if encs else []) + dim_red + ssl_layers
        label = f"{model_str} · {' + '.join(tech_parts)}" if tech_parts else model_str

    if "warmstart" in program_id.lower():
        label = f"{label} (Baseline)"
    return label, is_ensemble, bool(encs)


def disambiguate_group(
    items: list[dict],
    identical_warnings: list[list[str]],
    unresolved_warnings: list[list[str]],
) -> None:
    non_ws = [item for item in items if not item["is_warmstart"]]
    if len(non_ws) <= 1:
        return

    all_fb_keys = sorted({k for item in non_ws for k in item["fallback"].keys()})
    candidate_keys = PARAM_ORDER + all_fb_keys
    used_keys: list[set[str]] = [set() for _ in non_ws]
    chosen_tags: list[list[str]] = [[] for _ in non_ws]

    def effective_val(item: dict, key: str) -> str:
        if key in item["params"]:
            return item["params"][key]
        if key in item["fallback"]:
            return item["fallback"][key]
        return ABSENT_LABELS.get(key, "")

    def current_label(i: int) -> str:
        base = non_ws[i]["label"]
        return f"{base} ({', '.join(chosen_tags[i])})" if chosen_tags[i] else base

    for _ in range(3):
        by_label: dict[str, list[int]] = defaultdict(list)
        for i in range(len(non_ws)):
            by_label[current_label(i)].append(i)

        colliding = [idxs for idxs in by_label.values() if len({non_ws[i]["ast_sig"] for i in idxs}) > 1]
        if not colliding:
            break

        progressed = False
        for idxs in colliding:
            best_key: str | None = None
            best_score: tuple[int, int, int] = (0, 0, 0)
            for pos, key in enumerate(candidate_keys):
                if all(key in used_keys[i] for i in idxs):
                    continue
                vals = [effective_val(non_ws[i], key) for i in idxs]
                distinct_vals = set(vals)
                if len(distinct_vals) <= 1:
                    continue
                score = (len(distinct_vals), sum(1 for v in vals if v), -pos)
                if score > best_score:
                    best_score = score
                    best_key = key
            if best_key is None:
                continue
            progressed = True
            for i in idxs:
                used_keys[i].add(best_key)
                tag = effective_val(non_ws[i], best_key)
                if tag and tag not in chosen_tags[i]:
                    chosen_tags[i].append(tag)
        if not progressed:
            break

    final_by_label: dict[str, list[dict]] = defaultdict(list)
    for i, item in enumerate(non_ws):
        item["label"] = current_label(i)
        final_by_label[item["label"]].append(item)

    for grp in final_by_label.values():
        if len(grp) <= 1:
            continue
        pids = [g["entry"]["program_id"] for g in grp]
        if len({g["ast_sig"] for g in grp}) == 1:
            identical_warnings.append(pids)
        else:
            unresolved_warnings.append(pids)


def process_split(split_tag: str) -> None:
    pool_json = POOL_ROOT / split_tag / "candidate_pool.json"
    if not pool_json.exists():
        print(f"[SKIP] Missing {pool_json}")
        return

    raw_text = pool_json.read_text(encoding="utf-8-sig").strip()
    if not raw_text:
        print(f"[SKIP] Empty file: {pool_json}")
        return

    entries = json.loads(raw_text)
    records: list[dict] = []
    missing_enc: list[tuple[str, list[str]]] = []

    for entry in entries:
        pid = entry["program_id"]
        track = entry["track"]
        agent_type = "AgentSSL" if track.startswith("AgentSSL") else "AgentSL"
        code_path = resolve_code_path(entry, split_tag)
        if code_path is None:
            records.append({
                "entry": entry, "label": "Custom Model", "params": {}, "fallback": {},
                "agent_type": agent_type, "ast_sig": f"MISSING:{pid}", "is_warmstart": "warmstart" in pid.lower(),
            })
            continue

        raw_code = code_path.read_text(encoding="utf-8")
        class_node, agent_src = extract_fraud_agent(raw_code)
        base_label, is_ensemble, has_enc = build_base_label(class_node, agent_src, pid, track)
        if not has_enc:
            missing_enc.append((pid, extract_enc_clues(agent_src)))
        params, fallback = extract_params(class_node, agent_src, track, is_ensemble)
        records.append({
            "entry": entry, "label": base_label, "params": params, "fallback": fallback,
            "agent_type": agent_type, "ast_sig": normalize_ast_sig(class_node, agent_src),
            "is_warmstart": "warmstart" in pid.lower(),
        })

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        groups[(rec["label"], rec["agent_type"])].append(rec)

    identical_warnings: list[list[str]] = []
    unresolved_warnings: list[list[str]] = []
    for grp in groups.values():
        disambiguate_group(grp, identical_warnings, unresolved_warnings)

    long_labels: list[tuple[str, int, str]] = []
    for rec in records:
        rec["entry"]["method_label"] = rec["label"]
        if len(rec["label"]) > MAX_LABEL_LEN:
            long_labels.append((rec["entry"]["program_id"], len(rec["label"]), rec["label"]))

    tmp_path = pool_json.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(entries, indent=2), encoding="utf-8")
    tmp_path.replace(pool_json)

    max_len = max((len(r["label"]) for r in records), default=0)
    print(f"\n=== {split_tag} ({len(entries)} candidates) ===")
    for rec in records:
        print(f"  {rec['entry']['program_id']:<32} -> {rec['label']}")

    if missing_enc:
        print("\n  [MISSING ENCODING]")
        for pid, clues in missing_enc:
            print(f"    - {pid}")
            for c in clues:
                print(f"        {c}")
    if long_labels:
        print(f"\n  [LONG LABELS (>{MAX_LABEL_LEN} chars)]")
        for pid, n, lbl in long_labels:
            print(f"    - {pid} ({n}): {lbl}")
    if identical_warnings:
        print("\n  [IDENTICAL AST CODE]")
        for grp in identical_warnings:
            print(f"    - {', '.join(grp)}")
    if unresolved_warnings:
        print("\n  [UNRESOLVED COLLISIONS]")
        for grp in unresolved_warnings:
            print(f"    - {', '.join(grp)}")

    print(
        f"\n  [SUMMARY] max_len={max_len} | missing_enc={len(missing_enc)} "
        f"| long={len(long_labels)} | identical={len(identical_warnings)} "
        f"| collisions={len(unresolved_warnings)}"
    )


def main() -> None:
    for split_tag in SPLITS:
        process_split(split_tag)


if __name__ == "__main__":
    main()