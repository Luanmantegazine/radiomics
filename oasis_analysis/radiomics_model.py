#!/usr/bin/env python3
"""Evaluate a CN/AD model using original intensity and texture radiomics."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.modules["oasis_analysis.radiomics_model"] = sys.modules[__name__]

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin, VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from oasis_analysis._model_evaluation import (
    CLASSIFIERS,
    LABEL_TO_INT,
    classifier_and_grid,
    evaluate_model,
    run_logged_cli,
    validate_evaluation_options,
)
from oasis_analysis.demographic_baseline import sha256
from oasis_analysis.filter_supervised_labels import (
    COHORT_COLUMNS,
    ELIGIBILITY_COLUMN,
    LABEL_COLUMN,
    select_cn_ad_sessions,
)


ANALYSIS_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = ANALYSIS_DIR / "input/clinical_radiomics.csv"
LOCAL_INPUT = DEFAULT_INPUT.with_name("clinical_radiomic.csv")
DEFAULT_OUTPUT_DIR = ANALYSIS_DIR / "output/radiomics_model"
FEATURE_FAMILIES = ("firstorder", "glcm", "glrlm", "glszm", "gldm", "ngtdm")
FEATURE_PATTERN = re.compile(rf"^original_({'|'.join(FEATURE_FAMILIES)})_.+$")
TARGET_REGIONS = ("hippocampus", "amygdala", "entorhinal", "parahippocampal")
HIPPOCAMPAL_SUFFIXES = {"left", "right", "mean", "total", "asymmetry"}
RIDGE_C_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
EXPANDED_ELASTICNET_GRID = {
    "classifier__C": [0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0],
    "classifier__l1_ratio": [0.1, 0.25, 0.5, 0.75, 0.9],
}
LOGGER = logging.getLogger(__name__)


def radiomic_region(feature: str) -> str:
    suffix = feature.split("_", 3)[-1]
    if suffix in HIPPOCAMPAL_SUFFIXES:
        return "hippocampus"
    return suffix.removeprefix("left_").removeprefix("right_")


def load_radiomic_sessions(
    path: Path, *, target_rois: bool = False,
    feature_families: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Read session metadata and the explicitly allowed families from a wide CSV."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), [])
    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate input columns: {', '.join(duplicates)}")
    missing = sorted(set(COHORT_COLUMNS) - set(header))
    if missing:
        raise ValueError(f"Required input columns are absent: {', '.join(missing)}")
    features = [name for name in header if FEATURE_PATTERN.fullmatch(name)]
    if not features:
        raise ValueError("Input has no original first-order or texture radiomic features.")
    if feature_families is not None:
        requested = set(feature_families)
        if not requested or not requested.issubset(FEATURE_FAMILIES):
            raise ValueError(f"Select radiomic families from: {', '.join(FEATURE_FAMILIES)}")
        features = [name for name in features if name.split("_", 2)[1] in requested]
    if target_rois:
        regions = {feature: radiomic_region(feature) for feature in features}
        missing_regions = [region for region in TARGET_REGIONS if region not in regions.values()]
        if missing_regions:
            raise ValueError(f"Missing radiomic predictors for target regions: {', '.join(missing_regions)}")
        features = [feature for feature in features if regions[feature] in TARGET_REGIONS]
    if feature_families is not None:
        missing_families = set(feature_families) - {name.split("_", 2)[1] for name in features}
        if missing_families:
            raise ValueError(f"Missing predictors in selected regions for: {', '.join(sorted(missing_families))}")
    metadata = [*COHORT_COLUMNS, *([ELIGIBILITY_COLUMN] if ELIGIBILITY_COLUMN in header else [])]
    sessions = pd.read_csv(path, usecols=[*metadata, *features], low_memory=False,
                           dtype={"subject_id": str, "session_id": str})
    for key in ("subject_id", "session_id"):
        identifiers = sessions[key]
        if identifiers.isna().any() or identifiers.str.strip().eq("").any():
            raise ValueError(f"{key} contains missing identifiers.")
        if identifiers.str.strip().ne(identifiers).any():
            raise ValueError(f"{key} contains identifiers with surrounding whitespace.")
    if sessions["session_id"].duplicated().any():
        raise ValueError("Expected unique session_id values in the session table.")
    return sessions, features


class SpearmanFilter(SelectorMixin, BaseEstimator):
    """Keep the first predictor in CSV order among directly correlated predictors."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        if not 0 < self.threshold <= 1:
            raise ValueError("correlation-threshold must be greater than 0 and at most 1.")
        values = validate_data(self, X, dtype=float)
        ranks = rankdata(values, axis=0)
        correlation = np.atleast_2d(np.abs(np.corrcoef(ranks, rowvar=False)))
        self.representative_ = np.full(self.n_features_in_, -1, dtype=int)
        self.correlation_ = np.zeros(self.n_features_in_)
        for index in range(self.n_features_in_):
            if self.representative_[index] != -1:
                continue
            following = slice(index + 1, None)
            redundant = ((self.representative_[following] == -1)
                         & (correlation[index, following] >= self.threshold))
            removed = index + 1 + np.flatnonzero(redundant)
            self.representative_[removed] = index
            self.correlation_[removed] = correlation[index, removed]
        return self

    def _get_support_mask(self):
        check_is_fitted(self, "representative_")
        return self.representative_ == -1


SpearmanFilter.__module__ = "oasis_analysis.radiomics_model"


def radiomic_preprocessing(correlation_threshold: float | None = None) -> Pipeline:
    """Build a preprocessing block that can also be used in a combined pipeline."""
    steps = [
        ("median", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("nonconstant", VarianceThreshold()),
    ]
    if correlation_threshold is not None:
        steps.append(("correlation", SpearmanFilter(threshold=correlation_threshold)))
    steps.append(("zscore", StandardScaler()))
    return Pipeline(steps)


def describe_radiomic_preprocessing(preprocessing: Pipeline) -> dict:
    median = preprocessing.named_steps["median"]
    retained = preprocessing.named_steps["nonconstant"].get_support()
    scaler = preprocessing.named_steps["zscore"]
    names = median.feature_names_in_[retained]
    correlation = preprocessing.named_steps.get("correlation")
    removed_correlated = []
    if correlation is not None:
        removed_correlated = [
            {"feature": names[index], "retained_feature": names[representative],
             "absolute_spearman": float(correlation.correlation_[index])}
            for index, representative in enumerate(correlation.representative_)
            if representative != -1
        ]
        names = names[correlation.get_support()]
    return {
        "feature_names": names.tolist(),
        "removed_constant_features": median.feature_names_in_[~retained].tolist(),
        "removed_correlated_features": removed_correlated,
        "imputation_medians": dict(zip(median.feature_names_in_, median.statistics_.tolist())),
        "zscore_mean": scaler.mean_.tolist(),
        "zscore_scale": scaler.scale_.tolist(),
    }


def prepare_radiomic_cohort(
    input_path: Path, run_dir: Path, *, target_rois: bool,
    feature_families: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Select the eligible sessions and audit the raw radiomic predictor matrix."""
    sessions, features = load_radiomic_sessions(
        input_path, target_rois=target_rois, feature_families=feature_families,
    )
    kept, exclusions, stats = select_cn_ad_sessions(sessions)
    metadata = [column for column in [*COHORT_COLUMNS, ELIGIBILITY_COLUMN] if column in sessions]
    cohort = sessions.loc[kept, metadata].reset_index(drop=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    cohort.to_csv(run_dir / "cohort.csv", index=False)
    sessions.loc[exclusions.index, metadata].assign(
        exclusion_reason=exclusions,
    ).to_csv(run_dir / "excluded_sessions.csv", index=False)
    LOGGER.info("Cohort counts %s", json.dumps(stats, sort_keys=True))

    raw_values = sessions.loc[kept, features].reset_index(drop=True)
    X = raw_values.apply(pd.to_numeric, errors="coerce").astype(float)
    invalid = (X.isna() & raw_values.notna()) | np.isinf(X)
    if invalid.any().any():
        invalid_columns = invalid.columns[invalid.any()].tolist()
        raise ValueError(f"Non-numeric or infinite radiomic values in: {', '.join(invalid_columns)}")
    family = [name.split("_", 2)[1] for name in features]
    regions = [radiomic_region(name) for name in features]
    pd.DataFrame({
        "source_column": features,
        "family": family,
        "region": regions,
        "missing_in_cohort": X.isna().sum().to_numpy(),
    }).to_csv(run_dir / "feature_manifest.csv", index=False)
    LOGGER.info("Candidate predictors by family %s; missing cells %d",
                json.dumps(Counter(family), sort_keys=True), X.isna().sum().sum())
    LOGGER.info("Candidate predictors by region %s", json.dumps(Counter(regions), sort_keys=True))
    return cohort, X, stats


def default_radiomics_input() -> Path:
    if not DEFAULT_INPUT.exists() and LOCAL_INPUT.is_file():
        return LOCAL_INPUT
    return DEFAULT_INPUT


def run_model(
    input_path: Path, run_dir: Path, *, classifier: str = "elasticnet",
    outer_folds: int = 5, inner_folds: int = 3, random_state: int = 42,
    threshold: float = 0.5, bootstrap_resamples: int = 2000,
    fold_assignments: Path | None = None,
    correlation_threshold: float | None = None,
    target_rois: bool = True,
    tune_elasticnet: bool = False,
    feature_families: tuple[str, ...] | None = None,
) -> dict[str, float | int]:
    validate_evaluation_options(outer_folds, inner_folds, threshold, bootstrap_resamples)
    if tune_elasticnet and classifier != "elasticnet":
        raise ValueError("--tune-elasticnet requires --classifier elasticnet.")
    if correlation_threshold is not None and not 0 < correlation_threshold <= 1:
        raise ValueError("correlation-threshold must be greater than 0 and at most 1.")
    input_digest = sha256(input_path)
    assignment_digest = sha256(fold_assignments) if fold_assignments else None
    LOGGER.info("Dataset SHA-256 %s", input_digest)
    if assignment_digest:
        LOGGER.info("Fold assignments SHA-256 %s", assignment_digest)
    cohort, X, stats = prepare_radiomic_cohort(
        input_path, run_dir, target_rois=target_rois, feature_families=feature_families,
    )
    counts = cohort[LABEL_COLUMN].value_counts()
    if set(counts.index) != set(LABEL_TO_INT) or int(counts.min()) < outer_folds:
        raise ValueError("Each class needs at least one participant per outer fold.")
    features = X.columns.tolist()
    regions = [radiomic_region(name) for name in features]
    if classifier == "ridge":
        estimator = LogisticRegression(
            l1_ratio=0.0, solver="lbfgs", class_weight="balanced", max_iter=5000,
        )
        grid = {"classifier__C": list(RIDGE_C_GRID)}
    else:
        estimator, grid = classifier_and_grid(classifier, random_state)
        if tune_elasticnet:
            grid = EXPANDED_ELASTICNET_GRID
    preprocessing = radiomic_preprocessing(correlation_threshold)
    pipeline = Pipeline([("radiomics", preprocessing), ("classifier", estimator)])
    LOGGER.info("Correlation threshold %s", correlation_threshold)
    LOGGER.info("Classifier grid %s", json.dumps(grid, sort_keys=True))
    return evaluate_model(
        cohort, X, pipeline, grid, run_dir, classifier=classifier,
        outer_folds=outer_folds, inner_folds=inner_folds, random_state=random_state,
        threshold=threshold, bootstrap_resamples=bootstrap_resamples,
        fold_assignments=fold_assignments, report=LOGGER.info,
        describe_pipeline=lambda fitted: describe_radiomic_preprocessing(fitted.named_steps["radiomics"]),
        configuration={
            "input": str(input_path.resolve()),
            "input_sha256": input_digest,
            "fold_assignments_sha256": assignment_digest,
            "cohort_counts": stats,
            "feature_source_columns": features,
            "feature_pattern": FEATURE_PATTERN.pattern,
            "feature_families": sorted({name.split("_", 2)[1] for name in features}),
            "target_rois": target_rois,
            "expanded_elasticnet_grid": tune_elasticnet,
            "candidate_features_by_region": dict(Counter(regions)),
            "preprocessing": list(preprocessing.named_steps),
            "correlation_threshold": correlation_threshold,
            "correlation_selection_order": "CSV order" if correlation_threshold is not None else None,
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        help="Wide, labeled session CSV (default: input/clinical_radiomics.csv, "
                             "falling back to input/clinical_radiomic.csv).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory in which to create a separate directory for this run.")
    parser.add_argument("--classifier", choices=(*CLASSIFIERS, "ridge"), default="elasticnet")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--fold-assignments", type=Path)
    regions = parser.add_mutually_exclusive_group()
    regions.add_argument("--target-rois", action="store_true", dest="target_rois",
                         help="Use hippocampal, amygdala, entorhinal and parahippocampal predictors (default).")
    regions.add_argument("--all-rois", action="store_false", dest="target_rois",
                         help="Use radiomic predictors from all regions in the input.")
    parser.set_defaults(target_rois=True)
    parser.add_argument("--tune-elasticnet", action="store_true",
                        help="Search an expanded grid of C and l1_ratio in the inner folds.")
    parser.add_argument("--feature-families", nargs="+", choices=FEATURE_FAMILIES,
                        help="Restrict the candidate predictors to these families before preprocessing.")
    parser.add_argument(
        "--filter-correlations", "--correlation-threshold", dest="correlation_threshold",
        nargs="?", const=0.95, type=float, metavar="THRESHOLD",
        help="Enable training-fold filtering by absolute Spearman correlation, "
             "optionally specifying a threshold (defaults to 0.95 when enabled).",
    )
    args = parser.parse_args()
    input_path = args.input or default_radiomics_input()
    return run_logged_cli(
        args.output_dir, {"input": input_path}, args.classifier,
        lambda run_dir: run_model(
            input_path, run_dir, classifier=args.classifier, outer_folds=args.outer_folds,
            inner_folds=args.inner_folds, random_state=args.random_state, threshold=args.threshold,
            bootstrap_resamples=args.bootstrap_resamples, fold_assignments=args.fold_assignments,
            correlation_threshold=args.correlation_threshold,
            target_rois=args.target_rois,
            tune_elasticnet=args.tune_elasticnet,
            feature_families=tuple(args.feature_families) if args.feature_families else None,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
