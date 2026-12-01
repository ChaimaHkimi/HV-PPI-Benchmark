# Virus–Host Protein–Protein Interaction Prediction Using Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/Status-Active-brightgreen" alt="Status">
  <img src="https://img.shields.io/badge/Viruses-HIV--1%20%7C%20WNV%20%7C%20SARS--CoV--2-orange" alt="Viruses">
</p>

---

## Table of Contents

- [Overview](#overview)
- [Repository Structure](#repository-structure)
- [Data Description](#data-description)
  - [Raw Datasets](#raw-datasets)
  - [Negative Sampling Strategy](#negative-sampling-strategy)
  - [Processed Datasets](#processed-datasets)
- [Feature Representation](#feature-representation)
- [Experimental Design](#experimental-design)
  - [Data Splitting](#data-splitting)
  - [Class Imbalance Settings](#class-imbalance-settings)
  - [Machine Learning Models](#machine-learning-models)
- [Reproducibility](#reproducibility)
  - [Requirements](#requirements)
  - [Running the Code](#running-the-code)
  - [Random Seeds](#random-seeds)
  - [Hyperparameter Optimization](#Hyperparameter-Optimization)
  - [Feature Transformation and Scaling Strategy for Benchmarking](#Feature-Transformation-and-Scaling-Strategy-for-Benchmarking)
- [Results](#results)
- [Citation](#citation)
- [Licence](#Licence)
- [Contact](#contact)

---

## Overview

This repository provides the data, code, and configuration files associated with our study titled **Leveraging Artificial Intelligence for Predicting Human-Viral Protein-Protein Interactions: A Benchmarking Study to Address Key Challenges**.

The central objective is to systematically evaluate the ability of multiple machine learning classifiers predict virus–host protein pairs, across three viral systems and under varying levels of class imbalance — conditions that closely reflect the biological reality of PPI datasets.

**Viral systems studied:**

| Taxonomy ID | Family | Viral species |
|---|---|---|
| 11082 | Flaviviridae | West Nile Virus (WNV) |
| 11676 | Retroviridae | Human Immunodeficiency Virus 1 (HIV-1) |
| 2697049 | Coronaviridae| Severe Acute Respiratory Syndrome Coronavirus 2 (SARS-CoV-2) |

This work contributes a **benchmarking framework** that can be extended to other viral systems and descriptor types, supporting the development of computational tools for host-directed therapeutic target identification.

---

## Repository Structure

```
.
.
├── data/
│   ├── raw/                          # Original curated interaction datasets
│   │   ├── HIV-1/
│   │   │   ├── positive.csv          # Experimentally validated HIV-1–host PPIs
│   │   │   └── negative.csv          # Assumed non-interacting protein pairs
│   │   ├── WNV/
│   │   │   ├── positive.csv
│   │   │   └── negative.csv
│   │   └── SARS-CoV-2/
│   │       ├── positive.csv
│   │       └── negative.csv
│   │
│   └── processed/                    # Encoded datasets
│       ├── HIV-1/
│       │   ├── train_encoded/
│       │   │   ├── ratio1/
│       │   │   │   ├── HIV1_train_CT_R1.csv
│       │   │   │   ├── HIV1_train_AAC_R1.csv
│       │   │   │   └── ...
│       │   │   ├── ratio25/
│       │   │   ├── ratio50/
│       │   │   └── ratio100/
│       │   │
│       │   └── independent_encoded/
│       │       ├── ratio1/
│       │       │   ├── HIV1_ind_CT_R1.csv
│       │       │   ├── HIV1_ind_AAC_R1.csv
│       │       │   └── ...
│       │       ├── ratio25/
│       │       ├── ratio50/
│       │       └── ratio100/
│       │
│       ├── WNV/
│       │   ├── train_encoded/
│       │   │   ├── ratio1/
│       │   │   │   ├── WNV_train_CT_R1.csv
│       │   │   │   └── ...
│       │   │   ├── ratio25/
│       │   │   ├── ratio50/
│       │   │   └── ratio100/
│       │   │
│       │   └── independent_encoded/
│       │       ├── ratio1/
│       │       │   ├── WNV_ind_CT_R1.csv
│       │       │   └── ...
│       │       ├── ratio25/
│       │       ├── ratio50/
│       │       └── ratio100/
│       │
│       └── SARS-CoV-2/
│           ├── train_encoded/
│           │   ├── ratio1/
│           │   │   ├── SARS_train_CT_R1.csv
│           │   │   └── ...
│           │   ├── ratio25/
│           │   ├── ratio50/
│           │   └── ratio100/
│           │
│           └── independent_encoded/
│               ├── ratio1/
│               │   ├── SARS_ind_CT_R1.csv
│               │   └── ...
│               ├── ratio25/
│               ├── ratio50/
│               └── ratio100/
│
├── code/
│   └── main.py                       # Main entry point for training and evaluation
│
├── results/                          # Model performance metrics and output files
├── requirements.txt
└── README.md

```

---

## Data Description

### Raw Datasets

For each of the three viral systems, the `data/raw/` directory contains two files:

- **`positive.csv`** — experimentally validated virus–host PPIs curated from publicly available host-pathogen interaction databases, including IntAct, HPIDB, BioGRID, PHISTO, PHILM2WEB, and VirHostNet, depending on the viral system.
- **`negative.csv`** — assumed non-interacting protein pairs, constructed computationally (see [Negative Sampling Strategy](#negative-sampling-strategy) below).

> **Note:** The data provided in this repository `(data/)` is not a direct export of these source databases. Each dataset was filtered, manually curated, labeled, and encoded into descriptor-based feature representations (DPC, CT, PAAC, QSO, all) specifically for this benchmarking study. The resulting table structure, column layout, and feature encoding are original to this work and do not follow the schema of any of the source databases.

> **Note:** Protein sequences are **not** included in this repository. Each file contains protein indentifiers and protein names. Human protein entries are sourced from UniProt, while viral protein entries are sourced from RefSeq.

### Negative Sampling Strategy

Negative interactions (non-interacting pairs) were generated under the **Closed World Assumption (CWA)**: protein pairs absent from known interaction databases are treated as non-interacting. This is a widely adopted strategy in PPI prediction due to the absence of experimentally confirmed non-interactions.

**Important limitation:** Some negative samples may represent **undiscovered true interactions** (false negatives). 

### Processed Datasets

Processed datasets are organized by virus and class imbalance ratio under `data/processed/`. For each combination:

| File | Description |
|---|---|
| `train_encoded.csv` | Training dataset with encoded feature vectors |
| `independent_encoded.csv` | Held-out independent evaluation dataset |

**Available imbalance ratios (positive:negative):**

| Ratio | Folder |
|---|---|
| 1:1 | `ratio_1_1/` |
| 1:25 | `ratio_1_25/` |
| 1:50 | `ratio_1_50/` |
| 1:100 | `ratio_1_100/` |

---

## Feature Representation

Protein pairs are encoded using **descriptor-based feature extraction** methods applied independently to each protein sequence in the pair, then concatenated to form a joint feature vector.

The following sequence-derived descriptors are implemented:

| Descriptor | Abbreviation | Description | Feature Vector Size |
|---|---|---|---|
| Dipeptide Composition | DPC | Fraction of adjacent pairs of amino acids in a protein sequence | 400|
| Conjoint triad | CT | Dipoles and volumes of the side chains | 343 |
| Pseudo Amino Acid Composition (type I) | PAAC | Hydrophobicity, hydrophilicity, and side chain mass of the 20 natural amino acids | 21 |
| Quasi-Sequence Order | QSO | Hydrophobicity, hydrophilicity, polarity, side-chain volume| 42|
| Combination-set | DPC + CT + PAAC + QSO | Concatenation of multiple descriptors | 806 |

> **Note:** The feature encoding pipeline is **modular**: different descriptors can be selected via configuration parameters without modifying the core codebase.

---

## Experimental Design

### Data Splitting

Splitting is performed at the **interaction pair level**. To construct the independent evaluation set, ⅕ of the positive interactions (PI) and ⅕ of the negative interactions (NI) were randomly sampled based on the predefined imbalance ratio. The remaining were used for training. **No pair-level overlap exists between the two sets**.

```
Full Dataset [sampled at ratio r = 1:1 / 1:25 / 1:50 / 1:100]
│
├── Independent dataset 
│   ├── 1/5 → Positive Interactions (PI)
│   └── 1/5 → Negative Interactions (NI)
│
└── Training Dataset  
    └──  Remaining PPIs

```
> **Note:** Protein-level overlap between training and independent sets may still occur — a protein appearing in a training pair may appear in a different pair in the evaluation set. This is acknowledged as a limitation inherent to pair-level splitting strategies.


### Class Imbalance Settings

Four positive-to-negative imbalance ratios are used:

- **1:1** — balanced baseline
- **1:25** — mild imbalance
- **1:50** — moderate imbalance
- **1:100** — severe imbalance, approximating realistic biological conditions

These settings allow evaluation of model robustness across the full spectrum of imbalance levels encountered in real-world virus–host PPI datasets.

### Machine Learning Models

The following classifiers are benchmarked:

| Model | Abbreviation |
|---|---|
| Support Vector Machine | SVM |
| Random Forest | RF |
| Logistic Regression | LR |
| K-Nearest Neighbors | KNN |
| Gradient Boosting Machine | GBM |
| Gaussian Naïve Bayes | GNB |

Models are evaluated on the independent test set using standard binary classification metrics (Accuracy, AUROC, precision, recall, F1-score, MCC), with particular attention to performance under class imbalance.

---

## Reproducibility

### Requirements

Install all libraries and dependencies using:

**Option 1 — pip (standard Python environment)*
```bash
pip install -r requirements.txt
```
**Option 2 — Conda environment (recommended for Jupyter users)*
```bash
conda create -n ppi-env python=3.11.5
conda activate ppi-env
pip install -r requirements.txt
```
**Option 3 — Jupyter kernel registration (for Jupyter Notebook/Desktop users)*
```bash
pip install ipykernel
python -m ipykernel install --user --name ppi-env --display-name "PPI Benchmarking"
```
> **Note:** Python 3.11.5 was used in this study with dependencies listed in `requirements.txt/`.

### Running the Code

The main script accepts the following arguments:

```bash
python3 ./code/main.py --virus <virus> --ratio <ratio> --descriptor <descriptor>
```

**Arguments:**

| Argument | Options | Description |
|---|---|---|
| `--virus` | `hiv`, `wnv`, `sars_cov_2` | Viral system to use |
| `--ratio` | `1_1`, `1_25`, `1_50`, `1_100` | Class imbalance ratio |
| `--descriptor` | `DPC`, `CT`, `PAAC`, `QSO`, `all` | Feature descriptor |

**Example:**

```bash
python3 ./code/main.py --virus wnv --ratio 1_1 --descriptor DPC
```

This will train and evaluate all classifiers on WNV data at a 1:1 balanced ratio using dipeptide composition features, and write results to `results/`.

### Random Seeds

All experiments use **fixed random seeds** `random_state=0/` to ensure full reproducibility. 

### Hyperparameter Optimization

Hyperparameter tuning was performed using GridSearchCV with stratified k-fold cross-validation. A predefined search space was specified for each model and kept fixed across all experiments.

To ensure reproducibility, the cross-validation procedure was controlled using a fixed random seed (StratifiedKFold with `shuffle=True/` and `random_state=0/`), resulting in identical data splits across runs. Consequently, the grid search process is deterministic given the same input data. Although hyperparameters are selected dynamically based on cross-validation performance, repeated executions of the pipeline consistently yielded the same optimal configurations. This indicates that the selected hyperparameters correspond to a stable optimum within the defined search space. Overall, the combination of fixed data splits, controlled randomness, and explicitly defined hyperparameter ranges ensures that the optimization procedure is fully reproducible.

### Feature Transformation and Scaling Strategy for Benchmarking

To ensure a fair and consistent comparison across all machine learning models, a unified preprocessing strategy was adopted throughout the benchmarking framework.

First, a Box–Cox power transformation was applied to continuous features to reduce skewness and improve the approximation of Gaussian-like distributions. This transformation helps stabilize variance and improves the comparability of feature representations across the dataset. Since Box–Cox requires strictly positive values, a small constant (either 0.5 or 1) was added to features containing zeros or negative values prior to transformation. This transformation was applied consistently across all models to ensure that performance differences are not influenced by discrepancies in feature distributions, but instead reflect intrinsic differences between learning algorithms.

In addition, feature scaling was applied in a model-specific manner. Algorithms sensitive to feature magnitude (e.g., Support Vector Machines and distance-based methods) were trained using standardized features within dedicated pipelines, whereas scale-invariant models such as decision tree-based methods were used without scaling.

This combined strategy ensures that all models operate on a consistent transformed feature space while preserving model-specific requirements, enabling a fair benchmarking comparison.

---

## Results

This repository includes a single example result file under `results/`, provided to illustrate the output format produced by main.py. It does not represent the complete set of results. Output files include:

- Per-model evaluation metrics (AUROC, F1, MCC, etc.)
- Figures for performance visualization

For all results and a full discussion of results and their biological interpretation, refer to the associated publication (see [Citation](#citation)).


---

## Citation

If you use this repository or the associated datasets in your research, please cite:

```bibtex
@article{hkimi2027leveraging,
  author  = {Hkimi, Chaima and Kamoun, Selim and Khamessi, Oussema and Ghedira, Kais},
  title   = {Leveraging Artificial Intelligence for Predicting Human-Viral Protein-Protein Interactions: A Benchmarking Study to Address Key Challenges},
  journal = {Current Microbiology},
  year    = {2027},
  volume  = {84},
  number  = {1},
  pages   = {15},
  doi     = {10.1007/s00284-026-05204-6}
}
```

---
## Licence

This repository contains two categories of licensed material:

- Code (code/) is licensed under the MIT License.
- Negative datasets `(data/raw/*/negative.csv)` and processed/encoded datasets `(data/processed/)` are original work produced for this study and are licensed under Creative Commons Attribution 4.0 International (CC-BY 4.0). You are free to share and adapt this material for any purpose, provided appropriate credit is given.

**Note:** Third-party source data: Positive interaction records `(data/raw/*/positive.csv)` were retrieved and curated from public host-pathogen interaction databases — IntAct, BioGRID, HPIDB, PHISTO, PHILM2WEB, and VirHostNet, depending on the viral system. This repository does not claim ownership over these records and does not override or supersede their original licensing terms. Users wishing to redistribute the original positive interaction records should consult each source database directly.

See LICENSE (code) and DATA_LICENSE.md (data) for full license text.

## Contact

For questions, bug reports, or collaboration inquiries, please contact:

**[Chaima Hkimi]**
Laboratory of Bioinformatics, Biomathematics and Biostatistics (BIMS)
Institut Pasteur de Tunis — Université de Tunis El Manar
📧 [hkimichaima27@gmail.com] / 📧 [chaimahkimi@pasteur.utm.tn]

---

<p align="center">
  <sub>This repository is maintained as part of ongoing research in computational host–pathogen interaction prediction.</sub>
</p>
