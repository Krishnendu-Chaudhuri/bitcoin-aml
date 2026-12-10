# Anti-Money-Laundering on the Bitcoin Transaction Graph

A self-contained, CPU-only machine learning benchmark (`bitcoin_aml_graph_ml(2).ipynb`) evaluating tabular models on the **Elliptic Bitcoin Data Set** (Weber et al., 2019). The notebook investigates whether models trained on past Bitcoin transactions can flag illicit activity in future time steps, whether leakage-safe graph features improve predictive performance without neural message passing, and why models fail during concept drift.

## Overview & Key Findings

- **Compute-Light CPU Pipeline:** Evaluates Logistic Regression, Random Forest, XGBoost, and LightGBM without PyTorch, PyTorch Geometric (PyG), or GPU/CUDA dependencies. Neural-network baselines (MLP, GCN, GraphSAGE, GAT) were removed after the original benchmark showed the best GNN trailed tree models by ~0.15 F1.
- **Dataset Verification:** Reproduces all 9 published statistics of the Elliptic dataset (`203,769` transactions, `234,355` directed payment flows, `4,545` illicit and `42,019` licit labels, `166` raw features across `49` two-week time steps, `0` cross-timestep edges, and `1` connected component per time step).
- **Leakage-Safe Graph Features (190 features):** Computes in-degree, out-degree, per-timestep PageRank, 2-hop neighbourhood size, and in/out neighbour means of local features strictly within each time step and without labels. Truncated-graph checks at steps `10`, `34`, and `43` confirm `0.00e+00` maximum absolute difference.
- **Model Performance (Temporal Split: Train 1–34, Test 35–49):**
  - **LightGBM (`AF+G`)** (reference model by validation AP `0.992`): Test F1 `0.821`, Test AP `0.809` (`0.908` F1 before step 43, `0.032` after).
  - **XGBoost (`AF+G`)** (validation AP `0.992`): Test F1 `0.823`, Test AP `0.809` (`0.914` F1 before step 43, `0.031` after).
  - **Feature Ablation:** Adding leakage-safe graph features (`LF` → `LF+G`) improves LightGBM F1 from `0.771` to `0.812` and Random Forest F1 from `0.770` to `0.813`.
- **Concept Drift at Step 43 (Dark-Market Shutdown):** Every model collapses after step 43. Among the 10 nearest training neighbours, the mean illicit share for test illicit transactions drops from `0.685` (before step 43) to `0.094` (after step 43), while median KS feature shift rises from `0.105` to `0.415`. Rolling retraining with a 1-step label delay begins recovering only around steps 48–49.
- **Evaluation Pitfalls:** On LightGBM (`AF+G`), a random 70/30 split inflates F1 from `0.821` to `0.952`, and leaking neighbour labels across all steps inflates F1 to `0.864`.

## Notebook Structure

| Section | Topic | Description |
|---|---|---|
| **0** | Setup & Pipeline | Dependencies, CPU config, data loader, 190 graph features, metrics, Optuna tuning, drift/SHAP utilities, plotting |
| **1** | Data & Checks | Crosschecks 9 published Elliptic stats, connected components, and truncated-graph leakage invariance |
| **2** | Paper Baselines | Reproduces Weber et al. (2019) Table 1 Logistic Regression (`lbfgs` & `liblinear`) and Random Forest baselines |
| **3** | Tuning | 15 Optuna TPE trials each for XGBoost and LightGBM on validation AP (fit 1–24, validate 25–34) |
| **4** | Model Comparison | Evaluates 18 tabular configurations across `LF`, `AF`, `LF+G`, and `AF+G` with 2,000 time-step bootstrap draws and Holm-corrected paired tests |
| **5** | Graph Signal | Feature ablation isolating the incremental gain from leakage-safe graph features |
| **6** | Concept Drift | Pre/post-shutdown metrics, 10-NN training neighbour illicit share, and per-feature KS shift |
| **7** | Retraining | Rolling refit simulation before each test step with a 1-step label delay |
| **8** | Explainability | SHAP `TreeExplainer` feature importances and pre/post-shutdown group attributions |
| **9** | Evaluation Pitfalls | Quantifies score inflation from random splits and leaked neighbour labels |
| **10** | Takeaways | Summary of compute trade-offs, drift findings, and evaluation best practices |

## Requirements

Install the CPU-only Python dependencies (Python 3.10+ recommended):

```bash
pip install numpy pandas scipy scikit-learn xgboost lightgbm optuna shap matplotlib requests
```

> **Note:** No GPU, CUDA, PyTorch, or PyG installation is required. If `AUTO_DOWNLOAD = True`, `requests` downloads the dataset directly from the PyG data mirror as `.csv.zip` archives.

## Configuration

Key settings in **Cell 4** of the notebook:

| Parameter | Default | Description |
|---|---|---|
| `DATA_DIR` | `Path(r"C:\Users\JOY\Elliptic data\Data")` | Local directory containing Elliptic CSVs or `.csv.zip` files (update to your local path) |
| `CACHE_DIR` | `Path("./data/cache")` | Directory for cached `.npz` graph arrays, features, and predictions |
| `OUTPUT_DIR` | `Path("./outputs")` | Output directory when `SAVE_OUTPUTS = True` |
| `AUTO_DOWNLOAD` | `True` | Downloads `.csv.zip` files from the PyG mirror if missing from `DATA_DIR` |
| `VERIFY_SHA256` | `True` | Verifies pinned SHA-256 digests on `.csv.zip` archives |
| `USE_CACHE` | `True` | Caches intermediate `.npz` results keyed by configuration hash |
| `SAVE_OUTPUTS` | `False` | Set to `True` to export CSV result tables, `run_metadata.json`, and PNG figures to `OUTPUT_DIR` |
| `QUICK_MODE` | `False` | Set to `True` for a fast smoke test on time steps 20–45 with reduced budgets |
| `THREADS` | `2` | CPU thread count for Random Forest, XGBoost, and LightGBM |

## How to Run

1. Open `bitcoin_aml_graph_ml(2).ipynb` in JupyterLab, VS Code, or Google Colab.
2. Update `DATA_DIR` in **Cell 4** to a valid local path (or leave `AUTO_DOWNLOAD = True` to fetch the dataset into `DATA_DIR`).
3. *(Optional)* Set `QUICK_MODE = True` for a fast smoke test, or `SAVE_OUTPUTS = True` to save all result CSVs and metadata under `./outputs/results/`.
4. Run all cells sequentially. On a cached or standard CPU run, all stages complete in ~1–2 minutes.

## Reference

- Weber, M., Domeniconi, G., Chen, J., Weidele, D. K. I., Bellei, C., Robinson, T., & Leiserson, C. E. (2019). *Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics*. KDD Workshop on Anomaly Detection in Finance.
