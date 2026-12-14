# 📰 Graph-Based Fake News Detection on Twitter Retweet Propagation Trees

**Research paper** · HUTECH University · 2026
**Authors:** Nguyễn Đức Vinh, **Phan Xuân Dương**, Lê Nhật Tùng

📄 [Read the full paper (Vietnamese, PDF)](paper/graph-fake-news-detection_paper.pdf)

---

## 📌 Table of Contents
- [Overview](#-overview)
- [Research Questions](#-research-questions)
- [Data](#-data)
- [Models](#-models)
- [Experimental Protocol](#-experimental-protocol)
- [Key Results](#-key-results)
- [Power BI Dashboard](#-power-bi-dashboard)
- [Project Structure](#-project-structure)
- [Tech Stack](#-tech-stack)

---

## 📖 Overview
Fake news on social media leaves two kinds of evidence: **what the news says** (text semantics) and **how it spreads** (the retweet propagation tree). This project models each news item as a **graph**: nodes are users or propagation states with **768-dim BERT features**, and edges are retweets. It then measures how much each evidence source contributes, and whether that changes across datasets.

The pipeline goes: topology analysis → signal decomposition → common benchmark → per-model hyper-parameter tuning → comparison of 8 models on an independent test set → ablation → robustness.

## ❓ Research Questions
| | Question |
|---|---|
| **RQ1** | How much does the model rely on semantics, structural statistics and propagation relations, and how does this differ between *PolitiFact* and *GossipCop*? |
| **RQ2** | When each model is tuned separately and evaluated on the same official test set with the same seeds, how large are the gaps between model families? |
| **RQ3** | Does an adaptive three-branch router (AdaptiveEvidenceRouter) actually help, under ablation and robustness tests? |

## 🗂 Data
**UPFD** (User Preference-aware Fake News Detection) propagation graphs with BERT node features:

| Dataset | Domain | Note |
|---|---|---|
| **PolitiFact** | Political news | Small: 221 test graphs |
| **GossipCop** | Celebrity / entertainment news | Larger, more stable estimates |

## 🧠 Models
8 models, each with its own hyper-parameter search, trained on the train/val split and evaluated on the official test split over **10 seeds**:

| Family | Models |
|---|---|
| Text-only baselines | **Root-MLP** (root node only), **Mean-MLP** (mean of node features) |
| Graph Neural Networks | **GCN**, **GraphSAGE**, **BiGCN** (bi-directional propagation), **GCNFN** |
| Propagation-structure model | **PSGT** |
| Proposed analysis framework | **AdaptiveEvidenceRouter**: 3 branches (semantic / structural / propagation) with learned routing |

## 🔬 Experimental Protocol
- Cross-validated **hyper-parameter optimization** per model and dataset (`notebooks/hpo.ipynb`).
- Retrain on the full development data and evaluate once on the **official test set**.
- Report **mean ± std over seeds**, F1 (fake class), accuracy, ROC-AUC, confusion matrices and loss curves.
- **Ablation** (remove branches) and **robustness** tests for the router.

## 📊 Key Results
- **The signal is very different across datasets:** the root-node-only model reaches F1-fake **0.8372** on PolitiFact but only **0.7138** on GossipCop. There, Mean-MLP reaches **0.9584**. The tree-size gap between fake and real news also flips direction between the two datasets.
- **Best models:** **GraphSAGE (0.8401)** on PolitiFact and **PSGT (0.9773)** on GossipCop.
- **AdaptiveEvidenceRouter did not beat the baselines:** 0.8063 ± 0.0572 on PolitiFact (rank 8/8 on F1-fake, 4/8 on ROC-AUC) and 0.9721 ± 0.0042 on GossipCop (rank 4/8).
- **On PolitiFact's 221 test graphs, all 8 models fall within the test set's resolution**, so they cannot be statistically separated.

💡 **Takeaway:** more complex adaptive routing is **not automatically better**. Dataset characteristics decide which evidence matters. Ablation and robustness results are therefore read as *sensitivity analyses*, not as proof that adaptive routing is beneficial.

The figures below compare the 4 GNN baselines from `results/combined/` (not the full 8-model benchmark above).

<img src="results/combined/politifact/bert/all_models_comparison.png" width="700" alt="Model comparison – PolitiFact" />
<img src="results/combined/gossipcop/bert/all_models_comparison.png" width="700" alt="Model comparison – GossipCop" />

## 📈 Power BI Dashboard
<img src="powerbi/dashboard.png" width="900" alt="Power BI dashboard: F1 and ROC-AUC by model and dataset, mean ROC curves on PolitiFact and GossipCop" />

Built in Power BI Desktop from the combined result files in [`results/combined/`](results/combined/). These cover the **four GNN baselines in `src/models/`** (GraphSAGE, shown as GNN-SAGE, plus GCNFN, BiGCN and GNN-CL) with BERT features, not the full 8-model comparison of the paper, so the numbers differ from the Key Results above.

- **GossipCop is the easier dataset:** every baseline reaches F1 ≥ 0.916 and ROC-AUC ≥ 0.970; GraphSAGE is best (F1 0.969, AUC 0.994).
- **PolitiFact separates the models:** BiGCN, GCNFN and GraphSAGE reach F1 0.795–0.810 and AUC 0.872–0.894, while GNN-CL falls to F1 0.637 and AUC 0.669, which is also visible in its lower ROC curve.

<details>
<summary><b>Open the dashboard in Power BI Desktop</b></summary>

The dashboard is a **Power BI Project** ([`powerbi/FakeNewsGNN.pbip`](powerbi/)): the semantic model (TMDL) and the report (PBIR) are plain-text files, so every change shows up as a normal Git diff. It reads only the small CSV extracts in [`powerbi/data/`](powerbi/data/).

1. Install Power BI Desktop and turn on the Power BI Project (PBIP), TMDL and PBIR options under *File → Options and settings → Options → Preview features* (newer versions may already have them on).
2. Open `powerbi/FakeNewsGNN.pbip`.
3. *Home → Transform data → Edit parameters* → set **DataFolder** to the full path of this repo's `powerbi\data\` folder (keep the trailing `\`), then click **Refresh**.
</details>

## 📁 Project Structure
```text
notebooks/
├── eda_politifact.ipynb      # Topology & signal analysis
├── hpo.ipynb                 # Hyper-parameter optimization
├── politifact_run.ipynb      # Training / evaluation on PolitiFact
└── gossipcop_run.ipynb       # Training / evaluation on GossipCop
src/
├── models/                   # bigcn.py, gcnfn.py, gnn.py, gnncl.py
├── utils/                    # data loader, CV-HPO pipeline, evaluation helpers
└── compare_all.py            # Aggregate metrics & comparison plots
results/                      # Per-model, per-dataset metrics, per-seed predictions, ROC / loss / confusion plots
paper/                        # Final paper (PDF)
```

## 🛠 Tech Stack
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54) ![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white) ![PyG](https://img.shields.io/badge/PyTorch_Geometric-3C2179?style=for-the-badge&logo=pyg&logoColor=white) ![BERT](https://img.shields.io/badge/BERT_embeddings-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black) ![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white) ![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white) ![Jupyter](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=for-the-badge&logo=jupyter&logoColor=white) ![Power BI](https://img.shields.io/badge/power_bi-F2C811?style=for-the-badge&logo=powerbi&logoColor=black)

---
*Forked from [vinhngk5/graph-fake-news-detection](https://github.com/vinhngk5/graph-fake-news-detection) (co-author's repository).*
