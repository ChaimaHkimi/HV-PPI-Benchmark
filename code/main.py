"""
main.py — HV-PPI ML Benchmarking
Run the full ML pipeline (SVM, RF, KNN, LogReg, GNB, GBM) for a given
virus / imbalance ratio / feature descriptor combination.

Usage:
    python main.py --virus <virus> --ratio <ratio> --descriptor <descriptor>

Arguments:
    --virus       hiv | wnv | sars_cov_2
    --ratio       1_1 | 1_25 | 1_50 | 1_100
    --descriptor  DPC | CT | PAAC | QSO | COMB

Example:
    python main.py --virus wnv --ratio 1_1 --descriptor DPC
"""

import argparse
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import boxcox
from scipy.optimize import OptimizeWarning
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score, matthews_corrcoef
)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# File-path configuration
# Edit BASE_DATA_DIR to point to your local data root, or set the
# environment variable HPI_DATA_DIR before running.
#
# Actual folder structure (as committed in the repo):
#   data/Processed/<virus_folder>/train_encoded/ratio<N>/<prefix>_train_<DESCRIPTOR>_R<N>.csv
#   data/Processed/<virus_folder>/independent_encoded/ratio<N>/<prefix>_ind_<DESCRIPTOR>_R<N>.csv
#
# Ratio map:  1_1 → 1,  1_25 → 25,  1_50 → 50,  1_100 → 100
# ---------------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
 
BASE_DATA_DIR = os.environ.get(
    "HPI_DATA_DIR",
    os.path.join(REPO_ROOT, "data", "Processed")
)
# Map CLI virus name → folder name used on disk under data/Processed/
VIRUS_FOLDER = {
    "hiv":        "HIV-1",
    "wnv":        "WNV",
    "sars_cov_2": "SARS-CoV-2",
}

# Map CLI virus name → filename prefix for train files
VIRUS_TRAIN_PREFIX = {
    "hiv":        "hiv",
    "wnv":        "wnv",
    "sars_cov_2": "sars",
}

# Map CLI virus name → filename prefix for independent/test files
VIRUS_IND_PREFIX = {
    "hiv":        "hiv",
    "wnv":        "wnv",
    "sars_cov_2": "sars",
}

# Map CLI ratio string → numeric suffix used in file names
RATIO_SUFFIX = {
    "1_1":   "1",
    "1_25":  "25",
    "1_50":  "50",
    "1_100": "100",
}

OUTPUT_DIR = os.environ.get("HPI_OUTPUT_DIR", "results")


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def build_paths(virus: str, ratio: str, descriptor: str):
    """Return (train_path, test_path) for the requested combination."""
    folder       = VIRUS_FOLDER[virus]
    train_prefix = VIRUS_TRAIN_PREFIX[virus]
    ind_prefix   = VIRUS_IND_PREFIX[virus]
    r_num        = RATIO_SUFFIX[ratio]

    train_path = os.path.join(
        BASE_DATA_DIR, folder,
        "train_encoded", f"ratio{r_num}",
        f"{train_prefix}_train_{descriptor}_R{r_num}.csv"
    )
    test_path = os.path.join(
        BASE_DATA_DIR, folder,
        "independent_encoded", f"ratio{r_num}",
        f"{ind_prefix}_ind_{descriptor}_R{r_num}.csv"
    )
    return train_path, test_path


# ---------------------------------------------------------------------------
# Data loading & preprocessing
# ---------------------------------------------------------------------------

def load_data(train_path: str, test_path: str):
    train_data = pd.read_csv(train_path)
    test_data  = pd.read_csv(test_path)

    X_train = train_data.iloc[:, 2:-1]
    y_train = train_data["interaction"]
    X_test  = test_data.iloc[:, 2:-1]
    y_test  = test_data["interaction"]

    return X_train, y_train, X_test, y_test


def boxcox_transform(X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Apply Box-Cox transformation (with +1 shift) to both splits."""
    warnings.filterwarnings("ignore", category=OptimizeWarning)

    X_train_new = X_train + 1
    X_test_new  = X_test  + 1
    lambdas = {}

    for col in X_train_new.columns:
        try:
            if X_train_new[col].min() > 0:
                X_train_new[col], lambdas[col] = boxcox(X_train_new[col])
                X_test_new[col]  = boxcox(X_test_new[col], lmbda=lambdas[col])
            else:
                raise ValueError(f"{col} has non-positive values after shift.")
        except Exception as e:
            print(f"  [warn] Skipping Box-Cox for {col}: {e}")

    return X_train_new, X_test_new


# ---------------------------------------------------------------------------
# Model helpers
# ---------------------------------------------------------------------------

def tune_clf(clf, param_grid, X_train, y_train,
             scoring="recall", n_splits=5):
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    gs = GridSearchCV(clf, param_grid, cv=cv, scoring=scoring, n_jobs=-1)
    gs.fit(X_train, y_train)
    return gs.best_estimator_, gs.best_params_


def evaluate_model(model, X, y, model_name: str):
    y_pred       = model.predict(X)
    y_pred_proba = model.predict_proba(X)

    if y_pred_proba.shape[1] == 2:
        roc_auc = roc_auc_score(y, y_pred_proba[:, 1])
    else:
        roc_auc = roc_auc_score(y, y_pred_proba, multi_class="ovr")

    report = classification_report(y, y_pred, output_dict=True,
                                   zero_division=np.nan)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "precision_0":   report["0"]["precision"],
        "precision_1":   report["1"]["precision"],
        "recall_0":      report["0"]["recall"],
        "recall_1":      report["1"]["recall"],
        "f1_0":          report["0"]["f1-score"],
        "f1_1":          report["1"]["f1-score"],
        "specificity_0": tp / (tp + fn) if (tp + fn) > 0 else 0,
        "specificity_1": tn / (tn + fp) if (tn + fp) > 0 else 0,
        "mcc":           matthews_corrcoef(y, y_pred),
        "accuracy":      accuracy_score(y, y_pred),
        "ROC_AUC":       roc_auc,
    }
    df = pd.DataFrame(metrics, index=[model_name]).round(2)
    return df, cm


def plot_cm(cm, model_name: str, tag: str, out_dir: str):
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                xticklabels=["No Interaction", "Interaction"],
                yticklabels=["No Interaction", "Interaction"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name} — Confusion Matrix")
    path = os.path.join(out_dir, f"{tag}_{model_name}_cm.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Per-model definitions
# ---------------------------------------------------------------------------

def build_models():
    """Return list of (name, estimator, param_grid) tuples."""

    svm_pipe = Pipeline([("scaler", StandardScaler()),
                         ("svm", SVC(probability=True))])
    svm_grid = {
        "svm__C":      [0.0011, 0.005, 0.01, 0.05, 0.1, 1, 10, 20],
        "svm__kernel": ["linear"],
        "svm__gamma":  ["scale", "auto", 0.1, 0.5, 1, 5],
        "svm__degree": [2, 3, 4],
    }

    rf_base = RandomForestClassifier(random_state=0)
    rf_grid = {
        "n_estimators":      [10, 30, 50, 70, 100],
        "criterion":         ["gini", "entropy"],
        "max_depth":         [2, 3, 4],
        "min_samples_split": [2, 3, 4, 5],
        "min_samples_leaf":  [1, 2, 3],
        "bootstrap":         [True, False],
    }

    knn_pipe = Pipeline([("scaler", StandardScaler()),
                         ("knn", KNeighborsClassifier())])
    knn_grid = {
        "knn__n_neighbors": list(range(1, 12)),
        "knn__weights":     ["uniform", "distance"],
        "knn__p":           [1, 2],
    }

    lr_pipe = Pipeline([("scaler", StandardScaler()),
                        ("logreg", LogisticRegression())])
    lr_grid = {
        "logreg__penalty":  ["l2"],
        "logreg__C":        [0.01, 0.1, 1, 10],
        "logreg__solver":   ["liblinear"],
        "logreg__max_iter": [100, 500, 1000],
    }

    gnb_pipe = Pipeline([("scaler", StandardScaler()),
                         ("gnb", GaussianNB())])
    gnb_grid = {}

    gbm_base = GradientBoostingClassifier(random_state=0)
    gbm_grid = {
        "n_estimators":      [100, 200, 300],
        "learning_rate":     [0.01, 0.1, 0.2],
        "max_depth":         [3, 5, 7],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf":  [1, 2, 4],
    }

    return [
        ("SVM",        svm_pipe,  svm_grid),
        ("RF",         rf_base,   rf_grid),
        ("KNN",        knn_pipe,  knn_grid),
        ("LogReg",     lr_pipe,   lr_grid),
        ("GaussianNB", gnb_pipe,  gnb_grid),
        ("GradientBM", gbm_base,  gbm_grid),
    ]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(virus: str, ratio: str, descriptor: str):
    r_num   = RATIO_SUFFIX[ratio]
    tag     = f"{virus}_{descriptor}_R{r_num}"
    out_dir = os.path.join(OUTPUT_DIR, virus, f"ratio{r_num}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Virus: {virus}  |  Ratio: {ratio}  |  Descriptor: {descriptor}")
    print(f"{'='*60}\n")

    # --- Load data ---
    train_path, test_path = build_paths(virus, ratio, descriptor)
    print(f"Train : {train_path}")
    print(f"Test  : {test_path}\n")
    X_train, y_train, X_test, y_test = load_data(train_path, test_path)

    print(f"Train shape : {X_train.shape}  |  class dist: {y_train.value_counts().to_dict()}")
    print(f"Test  shape : {X_test.shape}   |  class dist: {y_test.value_counts().to_dict()}\n")

    # --- Preprocessing ---
    print("Applying Box-Cox transformation …")
    X_train_t, X_test_t = boxcox_transform(X_train, X_test)

    # --- Train & evaluate each model ---
    train_results, test_results = [], []

    for name, clf, grid in build_models():
        print(f"\n[{name}] Tuning hyperparameters …")
        best_clf, best_params = tune_clf(clf, grid, X_train_t, y_train)
        print(f"  Best params : {best_params}")

        train_df, train_cm = evaluate_model(best_clf, X_train_t, y_train, name)
        test_df,  test_cm  = evaluate_model(best_clf, X_test_t,  y_test,  name)

        print(f"  Train F1(1) : {train_df['f1_1'].values[0]}  "
              f"Test F1(1) : {test_df['f1_1'].values[0]}")

        plot_cm(test_cm, name, tag, out_dir)
        train_results.append(train_df)
        test_results.append(test_df)

    # --- Summary tables ---
    results_train = (pd.concat(train_results)
                       .sort_values("accuracy", ascending=False)
                       .round(2))
    results_test  = (pd.concat(test_results)
                       .sort_values("accuracy", ascending=False)
                       .round(2))

    train_csv = os.path.join(out_dir, f"evaluation_{tag}_train.csv")
    test_csv  = os.path.join(out_dir, f"evaluation_{tag}_test.csv")
    results_train.to_csv(train_csv)
    results_test.to_csv(test_csv)

    print(f"\n{'='*60}")
    print("TRAIN results:")
    print(results_train.to_string())
    print("\nTEST results:")
    print(results_test.to_string())
    print(f"\nresults saved to: {out_dir}")
    print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="HV-PPI ML benchmarking pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--virus", required=True,
        choices=list(VIRUS_FOLDER.keys()),
        help="Viral system to use"
    )
    parser.add_argument(
        "--ratio", required=True,
        choices=list(RATIO_SUFFIX.keys()),
        help="Class imbalance ratio"
    )
    parser.add_argument(
        "--descriptor", required=True,
        choices=["DPC", "CT", "PAAC", "QSO", "all"],
        help="Feature descriptor"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_pipeline(
        virus=args.virus,
        ratio=args.ratio,
        descriptor=args.descriptor,
    )
