# AgentSSL: Fraud Detection When Labeled Data Is Scarce

**[Live Interactive Case Study](https://a-partha.github.io/agent-ssl)**

An end-to-end empirical benchmark and interactive case study evaluating whether autonomous Machine Learning Engineering (MLE) agents can leverage unlabeled transaction data for high-imbalance fraud detection, and how to select the best production model under strict annotation budgets.

Inspired by the paper [*"AgentSSL: Can MLE Agents Leverage Unlabeled Data?"*](https://arxiv.org/pdf/2611.17323v1) by Lin et al. (`DOI: 10.48550/arXiv.2611.17323`).

---

## Executive Summary

In real-world payment fraud detection, ground-truth labels are delayed, expensive, and severely imbalanced (3.50% fraud rate). This repository implements an autonomous greedy-search MLE agent (`AgentSL` vs. `AgentSSL`) across **1%** and **10%** historical labeling budgets on **590,540** e-commerce transactions, followed by a rigorous evaluation of four model-selection strategies on a time-ordered future held-out set.

### Key Findings

| Metric | 1% Labeled Split (`pct_1`) | 10% Labeled Split (`pct_10`) |
| :--- | :---: | :---: |
| **Historical Labeled / Unlabeled Rows** | 4,724 / 467,708 | 47,243 / 425,189 |
| **Valid Candidate Models Generated** | 33 | 34 |
| **Warm-Start Baseline PR-AUC** (`LightGBM · Ordinal Enc`) | `0.3819` | `0.4404` |
| **Best Oracle Model PR-AUC** | `0.3924` (**+2.8%** lift) | `0.4715` (**+7.1%** lift) |
| **Best Oracle Architecture** | `LightGBM · Target Enc + Pseudo-Label (p>0.9)` (`AgentSSL`) | `XGBoost · Target Enc` (`AgentSL`) |
| **Lowest-Regret Selector** (25-Label Budget) | Feedback Metric — Noisy Validation (`0.0109` regret) | Feedback Metric — Noisy Validation (`0.0095` regret) |
| **Feedback Guide Reliability (Pearson $r$)** | Noisy Val: `+0.8172` (Reliable)<br>Unsupervised: `+0.0686` (Unreliable) | Noisy Val: `+0.9790` (Reliable)<br>Unsupervised: `-0.7501` (Misleading) |
| **Peak Fraud Caught (Active vs. IID Selection)** | `4.03x` | `4.90x` |
| **Selected Model Precision@1% (Top 1,181 Alerts)** | `82.3%` (`+1.3` pp vs. baseline) | `85.7%` (`+1.8` pp vs. baseline) |

### Core Takeaways
1. **Semi-supervised learning pays off most under extreme label scarcity:** At 1% labels, `AgentSSL` with confidence-threshold pseudo-labeling (`p>0.9`) outperforms all supervised candidates (`+2.8%` PR-AUC over baseline). At 10% labels, pure supervised learning (`AgentSL`) with target-encoded XGBoost leads (`+7.1%` PR-AUC).
2. **Noisy validation is a reliable search and selection guide:** 5-fold cross-validation on the small labeled set correlates strongly with true future held-out performance ($r = +0.8172$ at 1%, $r = +0.9790$ at 10%) and achieves the lowest selection regret using **zero** held-out labels.
3. **Label-free unsupervised proxies fail on imbalanced tabular fraud:** Silhouette-based cluster separation on unlabeled predictions is uncorrelated at 1% ($r = +0.0686$) and actively misleading at 10% ($r = -0.7501$).
4. **Active selection stretches limited test budgets:** When spending held-out labels to select a model (5–100 label ablation), scale-invariant vote-entropy active sampling uncovers up to **4.90x** more fraud cases than random stratified (IID) sampling.

---

## System Architecture & Methodology

### 01. Time-Ordered Data Setup
- **Dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) (Vesta Corporation & IEEE Computational Intelligence Society) — **590,540** transactions (**20,663** fraud, `3.50%`).
- **Temporal Split:** Strict chronological split into a **Historical Pool** (`472,432` rows, `3.51%` fraud) and a **Future Held-Out Set** (`118,108` rows, `3.44%` fraud) to prevent future data leakage.
- **Label Scarcity Regimes:** Historical pool is partitioned across **3 random seeds** (`0, 1, 2`) into `pct_1` (1% labeled / 99% unlabeled) and `pct_10` (10% labeled / 90% unlabeled).
- **Primary Metric:** Average Precision (**PR-AUC**) to properly reflect performance under severe class imbalance.

### 02. Autonomous Program Search (`src/agent_loop.py`, `src/evaluate.py`)
- **LLM Backbone:** `nvidia/nemotron-3.5-lightning-30b-a3b` via the NVIDIA Integrate OpenAI-compatible API.
- **Greedy Search Loop:** Starting from a supervised `LightGBM · Ordinal Enc` warm-start template, the agent iterates through four operators:
  1. **Draft:** Writes a new end-to-end `FraudAgent` Python implementation (`fit` / `predict`).
  2. **Debug:** Repairs runtime or validation errors (up to depth 5) without altering the core ML/SSL idea.
  3. **Improve:** Refines the current highest-scoring script (with stall-patience pivoting).
  4. **Analyze:** Summarizes execution logs and proxy scores into search memory.
- **Four Experimental Tracks:**
  - `AgentSL_N` / `AgentSL_U`: Supervised learning only (RF, XGBoost, LightGBM, stacking) guided by Noisy Validation or Unsupervised Metrics.
  - `AgentSSL_N` / `AgentSSL_U`: Semi-supervised learning (pseudo-labeling, self-training, co-training, Isolation Forests, PCA) guided by Noisy Validation or Unsupervised Metrics.
- **Execution Guardrails:** `120s` timeout and `4,096 MB` memory budget per candidate.

### 03. Program Selection & Evaluation (`src/additional_metrics.py`)
Candidate pools are evaluated against four selection strategies using **Selection Regret**:

$$\text{Selection Regret} = \text{Best Oracle Score} - \text{Selected Program Score}$$

1. **Feedback Metric Selection:** Picks the highest proxy score recorded during Program Search.
2. **Unsupervised Selection:** Computes a label-free cluster separation score on held-out predictions.
3. **IID Selection:** Evaluates candidates on a random stratified slice of held-out labels (10-seed average).
4. **Active Selection:** Allocates the test label budget to the most disputed transactions ranked by vote entropy (10-seed average).

### 04. Static Dashboard & Data Export (`src/export_site_data.py`, `site/`)
All precomputed metrics, Sankey flows, Precision-Recall curves, budget-scaling ablations, correlation scatters, and operational alert-capacity curves (`Recall@k`, `Precision@k` for $k \in [1\%, 10\%]$) are exported to lightweight JSON bundles (`site/data/manifest.json`, `pct_1.json`, `pct_10.json`) and rendered in a zero-build static web application (`HTML` / `CSS` / `Vanilla JS` + `Plotly.js`).

---

## Repository Structure

```text
agent-ssl/
├── site/                         # Static interactive case study (GitHub Pages)
│   ├── index.html                # Semantic 5-section layout
│   ├── styles.css                # Design tokens, responsive grid, accessible focus states
│   ├── app.js                    # Plotly charts, Sankey diagram, interactive explorers
│   └── data/
│       ├── manifest.json         # Available labeling budget splits
│       ├── pct_1.json            # Precomputed 1% labeled split bundle
│       └── pct_10.json           # Precomputed 10% labeled split bundle
├── src/
│   ├── warm_start.py             # Baseline LightGBM · Ordinal Enc FraudAgent template
│   ├── agent_loop.py             # Greedy search loop (Draft, Debug, Improve, Analyze)
│   ├── evaluate.py               # Sandboxed 3-seed candidate evaluator (Noisy Val / Unsup)
│   ├── select_program.py         # Selection strategies (Feedback, Unsup, IID, Active)
│   ├── additional_metrics.py     # Warm-start gap, budget scaling, correlation & PR analysis
│   └── export_site_data.py       # Exports experiment artifacts into site/data/*.json
├── candidate_pool/               # Generated FraudAgent scripts, metadata & cached predictions
├── results/                      # Oracle scores, selection regret, performance analysis
└── data/                         # Processed splits (labeled/unlabeled) & hidden held-out labels
```

---

## Quickstart: View the Interactive Dashboard Locally

No build step or Node.js toolchain is required. Serve the `site/` directory over a local HTTP server:

```bash
cd site
python -m http.server 8000
```

Then open `http://localhost:8000` in your browser.

---

## Reproducing the Full Benchmark Pipeline

### 1. Environment Setup
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install numpy pandas scikit-learn xgboost lightgbm openai python-dotenv matplotlib
```

Create a `.env` file in the repository root with your NVIDIA API key:
```env
NVIDIA_API_KEY=your_nvidia_api_key_here
```

### 2. Run Autonomous Program Search
Verify setup and API connectivity, then run the 4-track greedy search for each split:
```bash
python src/agent_loop.py --split pct_1 --check-only --ping
python src/agent_loop.py --split pct_1 --fresh
python src/agent_loop.py --split pct_10 --fresh
```

### 3. Run Performance Analysis & Budget Scaling
Compute warm-start gaps, 10-seed budget scaling (`5` to `100` labels), and proxy-to-oracle correlations:
```bash
python src/additional_metrics.py --split pct_1 --budgets 5,10,25,50,100 --seeds 10
python src/additional_metrics.py --split pct_10 --budgets 5,10,25,50,100 --seeds 10
```

### 4. Export Static Site Data
Regenerate `site/data/manifest.json`, `pct_1.json`, and `pct_10.json` from the latest experiment results:
```bash
python src/export_site_data.py
```

---

## References & Attribution

- **Paper:** Lin et al., *"AgentSSL: Can MLE Agents Leverage Unlabeled Data?"* — [arXiv:2611.17323](https://arxiv.org/pdf/2611.17323v1) (`DOI: 10.48550/arXiv.2611.17323`)
- **Dataset:** [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data) provided by [Vesta Corporation](https://www.vesta.io/) and [IEEE Computational Intelligence Society](https://cis.ieee.org/) on Kaggle.
- **Author:** Ani Partha — [GitHub](https://github.com/a-partha/agent-ssl) · [LinkedIn](https://www.linkedin.com/in/ani-partha/) · [Live Case Study](https://a-partha.github.io/agent-ssl)