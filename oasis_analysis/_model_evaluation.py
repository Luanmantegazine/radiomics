"""Shared nested CN/AD evaluation and artifacts for imaging models."""

from __future__ import annotations

import json
import logging
import math
import os
import platform
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp

os.environ.setdefault("MPLCONFIGDIR", "/tmp/oasis-analysis-matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import dump
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import SVC

from oasis_analysis.prepare_morphological_features import make_validation_folds


CLASSIFIERS = ("elasticnet", "svm", "rf", "xgboost")
LABEL_TO_INT = {"CN": 0, "AD": 1}
# The 5x3 nested search on the CN/AD cohort chose the smallest C (0.1) in
# every outer fold, with flat l1_ratio; the grid extends below it.
ELASTICNET_C_GRID = (0.003, 0.01, 0.03, 0.1, 1.0)
PARTICIPANT_COLUMNS = ["subject_id", "session_id", "supervised_label"]
STALE_OUTPUT_PATTERNS = (
    "fold_*_model.joblib",
    "fold_*_inner_search.csv",
    "fold_*_validation.csv",
    "fold_*_branch_search.csv",
    "fold_*_inner_predictions.csv",
)


def run_logged_cli(
    output_dir: Path, inputs: dict[str, Path], classifier: str,
    fit: Callable[[Path], dict[str, float | int]],
) -> int:
    """Keep each CLI run, including failures, in its own audit directory."""
    started = datetime.now(timezone.utc)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(dir=output_dir, prefix=started.strftime("%Y%m%dT%H%M%SZ-")))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(run_dir / "run.log", encoding="utf-8"), logging.StreamHandler()],
    )
    logging.captureWarnings(True)
    logger = logging.getLogger(__name__)
    sources = {name: str(path.resolve()) for name, path in inputs.items()}
    execution = {
        "started_at_utc": started.isoformat(),
        "status": "running",
        **sources,
        "arguments": sys.argv[1:],
    }
    execution_path = run_dir / "execution.json"
    execution_path.write_text(json.dumps(execution, indent=2) + "\n", encoding="utf-8")
    logger.info("Running %s on %s; results in %s", classifier, sources, run_dir)
    try:
        metrics = fit(run_dir)
        logger.info("OOF metrics %s", json.dumps(metrics, sort_keys=True))
        execution["status"] = "complete"
        return 0
    except (Exception, KeyboardInterrupt) as error:
        logger.exception("Model run failed")
        execution.update(status="failed", error=str(error) or type(error).__name__)
        return 130 if isinstance(error, KeyboardInterrupt) else 2
    finally:
        execution["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        execution_path.write_text(json.dumps(execution, indent=2) + "\n", encoding="utf-8")


def classifier_and_grid(name: str, random_state: int):
    if name == "elasticnet":
        estimator = LogisticRegression(
            l1_ratio=0.5, solver="saga", class_weight="balanced",
            max_iter=5000, tol=1e-3, random_state=random_state,
        )
        grid = {"classifier__C": list(ELASTICNET_C_GRID),
                "classifier__l1_ratio": [0.5]}
    elif name == "svm":
        estimator = SVC(probability=True, class_weight="balanced", random_state=random_state)
        grid = {"classifier__C": [0.1, 1.0, 10.0],
                "classifier__kernel": ["linear", "rbf"]}
    elif name == "rf":
        estimator = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", n_jobs=1, random_state=random_state
        )
        grid = {"classifier__max_depth": [None, 4],
                "classifier__min_samples_leaf": [1, 3]}
    elif name == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ValueError(
                "XGBoost is optional; install xgboost from oasis_analysis/requirements.txt "
                "before using --classifier xgboost."
            ) from error
        estimator = XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=150, n_jobs=1, random_state=random_state,
        )
        grid = {"classifier__max_depth": [2, 3],
                "classifier__learning_rate": [0.03, 0.1],
                "classifier__subsample": [0.8, 1.0]}
    else:
        raise ValueError(f"Unknown classifier: {name}")
    return estimator, grid


def checked_splits(splitter: StratifiedGroupKFold, X: pd.DataFrame,
                   y: np.ndarray, groups: np.ndarray, *, name: str):
    splits = list(splitter.split(X, y, groups))
    for fold, (train, validation) in enumerate(splits, start=1):
        if set(groups[train]) & set(groups[validation]):
            raise RuntimeError(f"Subject leakage in {name} fold {fold}.")
        if len(set(y[train])) != 2 or len(set(y[validation])) != 2:
            raise ValueError(f"{name} fold {fold} lacks CN or AD in train/validation.")
    return splits


def classification_metrics(y: np.ndarray, probability: np.ndarray,
                           threshold: float) -> dict[str, float | int]:
    prediction = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    recall = float(recall_score(y, prediction, zero_division=0))
    return {
        "roc_auc": float(roc_auc_score(y, probability)),
        "average_precision": float(average_precision_score(y, probability)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "recall": recall,
        "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
        "threshold": threshold,
    }


def bootstrap_auc_ci(y: np.ndarray, probability: np.ndarray,
                     *, resamples: int, random_state: int) -> tuple[float, float]:
    if resamples < 100:
        raise ValueError("bootstrap-resamples must be at least 100.")
    rng = np.random.default_rng(random_state)
    by_class = [np.flatnonzero(y == label) for label in (0, 1)]
    scores = np.empty(resamples, dtype=float)
    for index in range(resamples):
        sample = np.concatenate([rng.choice(indices, len(indices), replace=True)
                                 for indices in by_class])
        scores[index] = roc_auc_score(y[sample], probability[sample])
    low, high = np.quantile(scores, [0.025, 0.975])
    return float(low), float(high)


def calibration_table(y: np.ndarray, probability: np.ndarray,
                      *, bins: int = 10) -> tuple[pd.DataFrame, float]:
    rows = []
    for index in range(bins):
        lower, upper = index / bins, (index + 1) / bins
        mask = (probability >= lower) & (probability < upper if index < bins - 1
                                          else probability <= upper)
        if not mask.any():
            continue
        rows.append({"bin": index + 1, "lower": lower, "upper": upper,
                     "participants": int(mask.sum()),
                     "mean_probability_ad": float(probability[mask].mean()),
                     "observed_ad_fraction": float(y[mask].mean())})
    table = pd.DataFrame(rows)
    ece = float(sum(row["participants"] * abs(row["mean_probability_ad"] -
                                             row["observed_ad_fraction"])
                    for row in rows) / len(y))
    return table, ece


def save_calibration_plot(table: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(5.5, 5))
    axis.plot([0, 1], [0, 1], linestyle="--", color="0.5", label="Perfect calibration")
    axis.plot(table["mean_probability_ad"], table["observed_ad_fraction"],
              marker="o", label="Out-of-fold")
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted AD probability",
             ylabel="Observed AD fraction", title="Morphometric model calibration")
    axis.grid(alpha=0.2)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_performance_curves(
    y_true: np.ndarray,
    probability: np.ndarray,
    metrics: dict[str, float | int],
    path: Path,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, probability)
    precision, recall, _ = precision_recall_curve(y_true, probability)
    prevalence = float(np.mean(y_true))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(fpr, tpr, linewidth=2, label=f"AUC = {metrics['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="0.55", label="Chance")
    axes[0].set(xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curve")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.2)

    axes[1].plot(recall, precision, linewidth=2,
                 label=f"AP = {metrics['average_precision']:.3f}")
    axes[1].axhline(prevalence, linestyle="--", color="0.55",
                    label=f"Prevalence = {prevalence:.3f}")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    axes[1].legend(loc="lower left")
    axes[1].grid(alpha=0.2)

    fig.suptitle("Morphological model: pooled out-of-fold performance")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(
    metrics: dict[str, float | int], path: Path, threshold: float,
) -> None:
    matrix = np.array([
        [metrics["true_negative"], metrics["false_positive"]],
        [metrics["false_negative"], metrics["true_positive"]],
    ])
    fig, axis = plt.subplots(figsize=(5.2, 4.5))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            color = "white" if matrix[row, column] > matrix.max() / 2 else "black"
            axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                      color=color, fontsize=14)
    axis.set(
        xticks=[0, 1], yticks=[0, 1],
        xticklabels=["CN", "AD"], yticklabels=["CN", "AD"],
        xlabel=f"Predicted class (threshold = {threshold:g})",
        ylabel="True class", title="OOF confusion matrix",
    )
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def validate_evaluation_options(
    outer_folds: int, inner_folds: int, threshold: float, bootstrap_resamples: int,
) -> None:
    if outer_folds < 2:
        raise ValueError("outer-folds must be at least 2.")
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")
    if inner_folds < 2:
        raise ValueError("inner-folds must be at least 2.")
    if bootstrap_resamples < 100:
        raise ValueError("bootstrap-resamples must be at least 100.")


@dataclass
class FittedFold:
    estimator: object
    inner_search: pd.DataFrame
    best_params: dict
    inner_best_auc: float
    details: dict = field(default_factory=dict)
    branch_search: pd.DataFrame | None = None
    inner_predictions: pd.DataFrame | None = None


def search_classifier(pipeline, grid, X, y, inner_splits, classifier) -> GridSearchCV:
    pipeline = clone(pipeline)
    if classifier == "xgboost":
        # Match class_weight="balanced" used by the other classifiers.
        negatives, positives = np.bincount(y, minlength=2)
        pipeline.set_params(classifier__scale_pos_weight=negatives / positives)
    return GridSearchCV(
        pipeline, grid, scoring="roc_auc", cv=inner_splits,
        n_jobs=1, refit=True, error_score="raise", return_train_score=False,
    ).fit(X, y)


def search_table(search: GridSearchCV) -> pd.DataFrame:
    return pd.DataFrame(search.cv_results_).loc[
        :, ["params", *[f"split{i}_test_score" for i in range(search.n_splits_)],
            "mean_test_score", "std_test_score", "rank_test_score"]
    ]


def fit_classifier_fold(pipeline, grid, X, y, inner_splits, classifier) -> FittedFold:
    search = search_classifier(pipeline, grid, X, y, inner_splits, classifier)
    estimator = search.best_estimator_
    weight = estimator.named_steps["classifier"].get_params().get("scale_pos_weight")
    return FittedFold(
        estimator, search_table(search), search.best_params_, float(search.best_score_),
        details={"scale_pos_weight": float(weight) if weight is not None else None},
    )


def predict_classifier_fold(fitted, X) -> pd.DataFrame:
    return pd.DataFrame({"probability_ad": fitted.predict_proba(X)[:, 1]})


def evaluate_model(
    data: pd.DataFrame, X: pd.DataFrame, pipeline: object, grid: dict,
    output_dir: Path, *, classifier: str, outer_folds: int, inner_folds: int,
    random_state: int, threshold: float, bootstrap_resamples: int,
    fold_assignments: Path | None, configuration: dict,
    describe_pipeline: Callable[[object], dict], report: Callable[[str], None],
    fit_fold: Callable[..., FittedFold] = fit_classifier_fold,
    predict_fold: Callable[[object, pd.DataFrame], pd.DataFrame] = predict_classifier_fold,
) -> dict[str, float | int]:
    """Fit and audit nested CN/AD evaluation for a supplied predictor pipeline."""
    data = data.loc[:, PARTICIPANT_COLUMNS]
    y = data["supervised_label"].map(LABEL_TO_INT).to_numpy(dtype=int)
    groups = data["subject_id"].to_numpy()
    if fold_assignments is None:
        outer_splitter = StratifiedGroupKFold(
            n_splits=outer_folds, shuffle=True, random_state=random_state)
        outer_splits = checked_splits(outer_splitter, X, y, groups, name="outer")
    else:
        assignment_rows = data.to_dict("records")
        validation_folds = make_validation_folds(
            assignment_rows, outer_folds, random_state, fold_assignments)
        outer_splits = []
        for validation in validation_folds:
            validation_array = np.asarray(validation, dtype=int)
            held_out = set(validation)
            train_array = np.asarray(
                [index for index in range(len(data)) if index not in held_out], dtype=int)
            outer_splits.append((train_array, validation_array))
        reference = pd.read_csv(fold_assignments, dtype=str, keep_default_na=False)
        if "supervised_label" in reference:
            reference_labels = reference.set_index(PARTICIPANT_COLUMNS[:2])["supervised_label"]
            cohort_labels = data.set_index(PARTICIPANT_COLUMNS[:2])["supervised_label"]
            if not reference_labels.reindex(cohort_labels.index).eq(cohort_labels).all():
                raise ValueError("Fold assignment labels do not match the input cohort.")

    output_dir.mkdir(parents=True, exist_ok=True)
    for pattern in STALE_OUTPUT_PATTERNS:
        for stale in output_dir.glob(pattern):
            stale.unlink()
    probability = np.full(len(data), np.nan)
    fold_number = np.full(len(data), -1, dtype=int)
    fold_metrics = []
    fold_details = []
    inner_assignments = []
    validation_predictions = []
    for fold, (train, validation) in enumerate(outer_splits, start=1):
        if len(set(y[train])) != 2 or len(set(y[validation])) != 2:
            raise ValueError(f"Outer fold {fold} lacks CN or AD.")
        if min(Counter(y[train]).values()) < inner_folds:
            raise ValueError(f"Outer fold {fold} has too few examples for {inner_folds} inner folds.")
        inner_splitter = StratifiedGroupKFold(
            n_splits=inner_folds, shuffle=True, random_state=random_state + fold)
        inner_splits = checked_splits(
            inner_splitter, X.iloc[train], y[train], groups[train], name=f"inner/outer-{fold}")
        for inner_fold, (_, inner_validation) in enumerate(inner_splits, start=1):
            inner_assignments.append(data.iloc[train[inner_validation]].assign(
                outer_fold=fold, inner_validation_fold=inner_fold,
            ))
        fit = fit_fold(pipeline, grid, X.iloc[train], y[train], inner_splits, classifier)
        scored = predict_fold(fit.estimator, X.iloc[validation])
        predicted = scored["probability_ad"].to_numpy()
        probability[validation] = predicted
        fold_number[validation] = fold
        dump(fit.estimator, output_dir / f"fold_{fold:02d}_model.joblib")
        fit.inner_search.to_csv(output_dir / f"fold_{fold:02d}_inner_search.csv", index=False)
        if fit.branch_search is not None:
            fit.branch_search.to_csv(output_dir / f"fold_{fold:02d}_branch_search.csv", index=False)
        if fit.inner_predictions is not None:
            pd.concat([data.iloc[train].reset_index(drop=True), fit.inner_predictions], axis=1).to_csv(
                output_dir / f"fold_{fold:02d}_inner_predictions.csv", index=False)
        validation_predictions.append(scored.set_axis(validation))
        fold_table = pd.concat([data.iloc[validation].reset_index(drop=True).assign(fold=fold), scored], axis=1)
        fold_table.to_csv(output_dir / f"fold_{fold:02d}_validation.csv", index=False)
        fold_metric = classification_metrics(y[validation], predicted, threshold)
        fold_metrics.append({"fold": fold, "train_cn": int((y[train] == 0).sum()),
                             "train_ad": int((y[train] == 1).sum()),
                             "validation_cn": int((y[validation] == 0).sum()),
                             "validation_ad": int((y[validation] == 1).sum()),
                             **fold_metric})
        fold_details.append({
            "fold": fold,
            "inner_best_auc": fit.inner_best_auc,
            "best_params": fit.best_params,
            **fit.details,
            **describe_pipeline(fit.estimator),
            "train_subject_ids": groups[train].tolist(),
            "validation_subject_ids": groups[validation].tolist(),
        })
        report(f"Fold {fold}/{outer_folds}: inner AUC={fit.inner_best_auc:.3f}, "
               f"outer AUC={fold_metric['roc_auc']:.3f}")

    if not np.isfinite(probability).all() or (fold_number < 1).any():
        raise RuntimeError("Every participant must receive one outer validation prediction.")
    metrics = classification_metrics(y, probability, threshold)
    low, high = bootstrap_auc_ci(
        y, probability, resamples=bootstrap_resamples, random_state=random_state)
    metrics.update({"roc_auc_ci95_low": low, "roc_auc_ci95_high": high,
                    "participants": len(data), "cn_participants": int((y == 0).sum()),
                    "ad_participants": int((y == 1).sum())})
    calibration, ece = calibration_table(y, probability)
    metrics["expected_calibration_error"] = ece
    fold_aucs = [row["roc_auc"] for row in fold_metrics]
    metrics["fold_roc_auc_mean"] = float(np.mean(fold_aucs))
    metrics["fold_roc_auc_sd"] = float(np.std(fold_aucs, ddof=1))
    data.assign(validation_fold=fold_number).to_csv(
        output_dir / "fold_assignments.csv", index=False)
    pd.concat(inner_assignments, ignore_index=True).to_csv(
        output_dir / "inner_fold_assignments.csv", index=False)
    oof = data.copy()
    oof["fold"] = fold_number
    scored = pd.concat(validation_predictions).sort_index().reset_index(drop=True)
    oof = pd.concat([oof.reset_index(drop=True), scored], axis=1)
    oof["predicted_label"] = np.where(probability >= threshold, "AD", "CN")
    oof.to_csv(output_dir / "oof_predictions.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "fold_metrics.csv", index=False)
    calibration.to_csv(output_dir / "calibration.csv", index=False)
    save_calibration_plot(calibration, output_dir / "calibration.png")
    save_performance_curves(y, probability, metrics, output_dir / "performance_curves.png")
    save_confusion_matrix(metrics, output_dir / "confusion_matrix.png", threshold)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    software = {"python": platform.python_version(), "numpy": np.__version__,
                "pandas": pd.__version__, "scikit_learn": sklearn.__version__}
    if classifier == "xgboost":
        import xgboost
        software["xgboost"] = xgboost.__version__
    configuration = {
        **configuration,
        "classifier": classifier,
        "outer_cv": "StratifiedGroupKFold" if fold_assignments is None else "provided_assignments",
        "fold_assignments": str(fold_assignments.resolve()) if fold_assignments else None,
        "inner_cv": "StratifiedGroupKFold", "group": "subject_id",
        "outer_folds": outer_folds, "inner_folds": inner_folds,
        "random_state": random_state, "bootstrap_resamples": bootstrap_resamples,
        "bootstrap_method": "Stratified subject bootstrap of pooled outer-fold predictions; percentile 95% CI",
        "threshold": threshold, "zscore": "Fit within each inner and outer training split",
        "classifier_grid": grid,
        "fold_details": fold_details,
        "software": software,
    }
    (output_dir / "run_config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    return metrics
