# Virus–Host Protein–Protein Interaction Prediction Using Machine Learning

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" alt="Python">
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
- [Results](#results)
- [Limitations](#limitations)
- [Citation](#citation)
- [Contact](#contact)

---

## Overview

This repository provides the data, code, and configuration files associated with our study on **Leveraging Artificial Intelligence for Predicting Human-Viral Protein-Protein Interactions: A Benchmarking Study to Address Key Challenges**.

The central objective is to systematically evaluate the ability of multiple machine learning classifiers to distinguish interacting from non-interacting virus–host protein pairs, across three viral systems and under varying levels of class imbalance — conditions that closely reflect the biological reality of PPI datasets.

**Viral systems studied:**

| Virus | Abbreviation | Biological Context |
|---|---|---|
| Human Immunodeficiency Virus 1 | HIV-1 | Retrovirus; chronic immunodeficiency |
| West Nile Virus | WNV | Flavivirus; neuroinvasive arboviral disease |
| Severe Acute Respiratory Syndrome Coronavirus 2 | SARS-CoV-2 | Betacoronavirus; COVID-19 |

This work contributes a **benchmarking framework** that can be extended to other viral systems and descriptor types, supporting the development of computational tools for host-directed therapeutic target identification.

---

## Repository Structure

```
.
├── data/
│   ├── raw/                          # Original curated interaction datasets
│   │   ├── hiv/
│   │   │   ├── positive.tsv          # Experimentally validated HIV-1–host PPIs
│   │   │   └── negative.tsv          # Assumed non-interacting protein pairs
│   │   ├── wnv/
│   │   │   ├── positive.tsv
│   │   │   └── negative.tsv
│   │   └── sars_cov_2/
│   │       ├── positive.tsv
│   │       └── negative.tsv
│   │
│   └── processed/                    # Encoded datasets, split by virus and ratio
│       ├── hiv/
│       │   └── ratio_*/
│       │       ├── train_encoded.csv
│       │       └── independent_encoded.csv
│       ├── wnv/
│       │   └── ratio_*/
│       │       ├── train_encoded.csv
│       │       └── independent_encoded.csv
│       └── sars_cov_2/
│           └── ratio_*/
│               ├── train_encoded.csv
│               └── independent_encoded.csv
│
├── code/
│   ├── main.py                       # Main entry point for training and evaluation
│   ├── data_loader.py                # Dataset loading and preprocessing utilities
│   ├── feature_encoding.py           # Descriptor-based feature extraction pipeline
│   └── models.py                     # Classifier definitions and training routines
│
├── configs/                          # Configuration files (descriptors, seeds, ratios)
├── results/                          # Model performance metrics and output files
└── README.md
```

---

## Data Description

### Raw Datasets

For each of the three viral systems, the `data/raw/` directory contains two files:

- **`positive.tsv`** — experimentally validated virus–host PPIs curated from established interaction databases (e.g., VirusMentha, IntAct, HPIDB).
- **`negative.tsv`** — assumed non-interacting protein pairs, constructed computationally (see [Negative Sampling Strategy](#negative-sampling-strategy) below).

> **Note:** Protein sequences are **not** included in this repository. Each file contains protein identifiers (UniProt accession numbers). Sequences can be retrieved directly from [UniProt](https://www.uniprot.org/) using the provided identifiers.

### Negative Sampling Strategy

Negative interactions (non-interacting pairs) were generated under the **Closed World Assumption (CWA)**: protein pairs absent from known interaction databases are treated as non-interacting. This is a widely adopted strategy in PPI prediction due to the absence of experimentally confirmed non-interactions.

**Important limitation:** Some negative samples may represent **undiscovered true interactions** (false negatives). This is an inherent limitation of the field and is discussed further in the [Limitations](#limitations) section.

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

| Descriptor | Abbreviation | Description |
|---|---|---|
| Dipeptide Composition | DPC | Frequency of all 400 dipeptide combinations |
| Composition–Transition–Distribution | CT | Physicochemical property groupings and transitions |
| Pseudo Amino Acid Composition | PAAC | Sequence-order information via correlation factors |
| Quasi-Sequence Order | QSO | Long-range sequence-order coupling |
| Combined descriptor | COMB | Concatenation of multiple descriptors |

The feature encoding pipeline is **modular**: different descriptors can be selected via configuration parameters without modifying the core codebase.

---

## Experimental Design

### Data Splitting

- Splitting is performed at the **interaction pair level**
- Training and independent evaluation sets are constructed with **no overlap at the pair level**
- **Protein-level overlap** between training and independent sets may occur (i.e., a protein appearing in a training pair may also appear in an evaluation pair, but in a different combination)
- This is acknowledged as a limitation and is consistent with common practice in the field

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

Models are evaluated on the independent test set using standard binary classification metrics (AUROC, precision, recall, F1-score, MCC), with particular attention to performance under class imbalance.

---

## Reproducibility

### Requirements

Install all dependencies using:

```bash
pip install -r requirements.txt
```

Python 3.8 or higher is recommended.

### Running the Code

The main script accepts the following arguments:

```bash
python main.py --virus <virus> --ratio <ratio> --descriptor <descriptor>
```

**Arguments:**

| Argument | Options | Description |
|---|---|---|
| `--virus` | `hiv`, `wnv`, `sars_cov_2` | Viral system to use |
| `--ratio` | `1_1`, `1_25`, `1_50`, `1_100` | Class imbalance ratio |
| `--descriptor` | `DPC`, `CT`, `PAAC`, `QSO`, `COMB` | Feature descriptor |

**Example:**

```bash
python main.py --virus hiv --ratio 1_25 --descriptor DPC
```

This will train and evaluate all classifiers on HIV-1 data at a 1:25 imbalance ratio using dipeptide composition features, and write results to `results/`.

### Random Seeds

All experiments use **fixed random seeds** to ensure full reproducibility. Seed values are defined in the configuration files under `configs/`. To reproduce a specific experimental condition, use the corresponding configuration file without modifying seed parameters.

---

## Results

Model performance results are stored in the `results/` directory, organized by virus, imbalance ratio, and descriptor. Output files include:

- Per-model evaluation metrics (AUROC, F1, MCC, etc.)
- Summary comparison tables across classifiers
- Figures for performance visualization

For a full discussion of results and their biological interpretation, refer to the associated publication (see [Citation](#citation)).

---

## Limitations

The following limitations should be considered when interpreting results:

- **False negatives in negative sets:** Negative samples are constructed under the Closed World Assumption; some may represent true but uncharacterized interactions.
- **Protein-level data leakage:** Pair-level splitting does not prevent individual proteins from appearing in both training and evaluation sets. This may inflate performance estimates.
- **Sequences not included:** Protein sequences are not redistributed in this repository; users must retrieve them from UniProt.
- **Generalizability:** Models are trained and evaluated on curated benchmark datasets; performance on novel or low-coverage viral systems may differ.

---

## Citation

If you use this repository or the associated datasets in your research, please cite:

```bibtex
@article{yourpaper2024,
  author  = {Author, A. and Author, B.},
  title   = {Title of the paper},
  journal = {Journal Name},
  year    = {2024},
  volume  = {X},
  pages   = {XX--XX},
  doi     = {10.XXXX/XXXXXX}
}
```

---

## Contact

For questions, bug reports, or collaboration inquiries, please contact:

**[Your Name]**
Laboratory of Bioinformatics, Biomathematics and Biostatistics (BIMS)
Institut Pasteur de Tunis — Université de Tunis El Manar
📧 [your.email@example.com]

---

<p align="center">
  <sub>This repository is maintained as part of ongoing research in computational host–pathogen interaction prediction.</sub>
</p>
