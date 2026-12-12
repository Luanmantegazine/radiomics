#!/usr/bin/env python3
"""Nested, subject-grouped CN/AD evaluation of morphometric measurements.

Read the filtered table with original volumes and eTIV. Prepared out-of-fold
feature CSVs are for audit only: residualization must be refit inside every
inner and outer training split during model selection.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

if __name__ == "__main__":
    # Keep serialized pipelines importable when this file is launched directly.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    sys.modules["oasis_analysis.morphological_model"] = sys.modules[__name__]

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oasis_analysis._model_evaluation import (
    CLASSIFIERS,
    ELASTICNET_C_GRID,
    LABEL_TO_INT,
    classifier_and_grid,
    evaluate_model,
    validate_evaluation_options,
)
from oasis_analysis.prepare_morphological_features import (
    DEFAULT_ASYMMETRY_PAIRS,
    DEFAULT_SOURCE_COLUMNS,
    EXTENDED_ASYMMETRY_PAIRS,
    EXTENDED_SOURCE_COLUMNS,
    adjusted_name,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output/morphological_model"
AGE_COLUMN = "age_at_mri"
SEX_COLUMN = "sex"
SEX_CATEGORIES = ("F", "M")


def male_indicator(X: pd.DataFrame) -> np.ndarray:
    """Return 1.0 for male and 0.0 for female participants."""
    return (X.loc[:, SEX_COLUMN].astype(str) == "M").to_numpy(dtype=float)


def fit_cn_regression(
    design: np.ndarray, targets: np.ndarray, covariates: list[str]
) -> list[dict[str, object]]:
    """Fit target = intercept + covariates using control rows only."""
    rows = design.shape[0]
    full_design = np.column_stack([np.ones(rows), design])
    if rows < full_design.shape[1] + 1:
        raise ValueError(
            f"CN-normative adjustment needs more than {full_design.shape[1]} "
            "CN training rows."
        )
    if np.linalg.matrix_rank(full_design) < full_design.shape[1]:
        raise ValueError(
            "CN training covariates are collinear or constant; check that both "
            "sexes and varied ages and eTIV are present among CN rows."
        )
    coefficients, *_ = np.linalg.lstsq(full_design, targets, rcond=None)
    return [
        {
            "intercept": float(coefficients[0, column]),
            "coefficients": {
                name: float(coefficients[index + 1, column])
                for index, name in enumerate(covariates)
            },
            "cn_training_rows": int(rows),
        }
        for column in range(targets.shape[1])
    ]


class ETIVAdjustedFeatures(TransformerMixin, BaseEstimator):
    """Adjust measurements using only the CN rows passed to fit.

    By default volumes are residualized on eTIV (or divided by it) and cortical
    thickness is copied unchanged. With ``adjust_age_sex`` volumes are
    residualized on eTIV, age and sex and thickness on age and sex (a
    CN-normative, W-score style adjustment). ``include_demographics`` appends
    age and a male indicator as features.
    """

    def __init__(self, *, extended_data: bool = False, asymmetry: bool = False,
                 proportional: bool = False, adjust_age_sex: bool = False,
                 include_demographics: bool = False):
        self.extended_data = extended_data
        self.asymmetry = asymmetry
        self.proportional = proportional
        self.adjust_age_sex = adjust_age_sex
        self.include_demographics = include_demographics

    def _volume_name(self, target: str) -> str:
        name = adjusted_name(target, self.proportional)
        if not self.adjust_age_sex:
            return name
        if self.proportional:
            return f"{name}_age_sex_residual"
        return name.replace("_residual_mm3", "_age_sex_etiv_residual_mm3")

    def _volume_values(self, X: pd.DataFrame, target: str) -> np.ndarray:
        volume = X.loc[:, self.mapping_[target]].to_numpy(dtype=float)
        if self.proportional:
            return volume / X.loc[:, self.mapping_["etiv_mm3"]].to_numpy(dtype=float)
        return volume

    def _covariates(self, X: pd.DataFrame, names: list[str]) -> np.ndarray:
        columns = {
            "etiv_mm3": lambda: X.loc[:, self.mapping_["etiv_mm3"]].to_numpy(dtype=float),
            AGE_COLUMN: lambda: X.loc[:, AGE_COLUMN].to_numpy(dtype=float),
            "male": lambda: male_indicator(X),
        }
        return np.column_stack([columns[name]() for name in names])

    @staticmethod
    def _predict(fit: dict[str, object], covariates: np.ndarray,
                 names: list[str]) -> np.ndarray:
        coefficients = fit["coefficients"]
        return fit["intercept"] + covariates @ np.asarray(
            [coefficients[name] for name in names], dtype=float)

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> ETIVAdjustedFeatures:
        mapping = EXTENDED_SOURCE_COLUMNS if self.extended_data else DEFAULT_SOURCE_COLUMNS
        pairs = (
            (EXTENDED_ASYMMETRY_PAIRS if self.extended_data else DEFAULT_ASYMMETRY_PAIRS)
            if self.asymmetry else {}
        )
        self.mapping_ = mapping
        self.volume_targets_ = [
            target for target in mapping if target != "etiv_mm3" and target.endswith("_mm3")
        ]
        self.thickness_targets_ = [
            target for target in mapping if target.endswith("_thickness_mm")
        ]
        self.asymmetry_pairs_ = pairs
        self.volume_covariates_ = (
            ([] if self.proportional else ["etiv_mm3"]) + [AGE_COLUMN, "male"]
            if self.adjust_age_sex else []
        )
        self.thickness_covariates_ = [AGE_COLUMN, "male"] if self.adjust_age_sex else []
        thickness_names = [
            f"{target}_age_sex_residual" if self.adjust_age_sex else target
            for target in self.thickness_targets_
        ]
        demographic_names = [AGE_COLUMN, "male"] if self.include_demographics else []
        self.feature_names_ = [
            *(self._volume_name(target) for target in self.volume_targets_),
            *thickness_names, *pairs, *demographic_names,
        ]
        self.cn_fits_ = {}
        if self.adjust_age_sex:
            if y is None:
                raise ValueError("Age/sex adjustment requires training labels.")
            controls = np.asarray(y) == LABEL_TO_INT["CN"]
            control_rows = X.loc[controls]
            groups = (
                (self.volume_targets_, self.volume_covariates_,
                 lambda target: self._volume_values(control_rows, target)),
                (self.thickness_targets_, self.thickness_covariates_,
                 lambda target: control_rows.loc[:, mapping[target]].to_numpy(dtype=float)),
            )
            for targets, covariates, values in groups:
                if not targets:
                    continue
                fits = fit_cn_regression(
                    self._covariates(control_rows, covariates),
                    np.column_stack([values(target) for target in targets]),
                    covariates,
                )
                self.cn_fits_.update(dict(zip(targets, fits)))
        elif not self.proportional:
            if y is None:
                raise ValueError("Residual adjustment requires training labels.")
            labels = np.asarray(y)
            controls = labels == LABEL_TO_INT["CN"]
            if controls.sum() < 2:
                raise ValueError("Residual adjustment needs at least two CN training rows.")
            etiv = X.loc[:, mapping["etiv_mm3"]].to_numpy(dtype=float)[controls]
            centered = etiv - etiv.mean()
            denominator = float(np.dot(centered, centered))
            if denominator <= 0:
                raise ValueError("CN training eTIV has zero variance.")
            for target in self.volume_targets_:
                volumes = X.loc[:, mapping[target]].to_numpy(dtype=float)[controls]
                mean_volume = float(volumes.mean())
                slope = float(np.dot(centered, volumes - mean_volume) / denominator)
                self.cn_fits_[target] = {
                    "intercept": mean_volume - slope * float(etiv.mean()),
                    "slope": slope,
                    "cn_training_rows": int(controls.sum()),
                }
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.adjust_age_sex:
            return self._transform_age_sex(X)
        etiv = X.loc[:, self.mapping_["etiv_mm3"]].to_numpy(dtype=float)
        features = []
        for target in self.volume_targets_:
            volume = X.loc[:, self.mapping_[target]].to_numpy(dtype=float)
            if self.proportional:
                adjusted = volume / etiv
            else:
                fit = self.cn_fits_[target]
                adjusted = volume - (fit["intercept"] + fit["slope"] * etiv)
            features.append(adjusted)
        for target in self.thickness_targets_:
            features.append(X.loc[:, self.mapping_[target]].to_numpy(dtype=float))
        for left_target, right_target in self.asymmetry_pairs_.values():
            left = X.loc[:, self.mapping_[left_target]].to_numpy(dtype=float)
            right = X.loc[:, self.mapping_[right_target]].to_numpy(dtype=float)
            features.append((left - right) / (left + right))
        features.extend(self._demographic_features(X))
        return np.column_stack(features)

    def _demographic_features(self, X: pd.DataFrame) -> list[np.ndarray]:
        if not self.include_demographics:
            return []
        return [X.loc[:, AGE_COLUMN].to_numpy(dtype=float), male_indicator(X)]

    def _transform_age_sex(self, X: pd.DataFrame) -> np.ndarray:
        features = []
        volume_covariates = self._covariates(X, self.volume_covariates_)
        for target in self.volume_targets_:
            features.append(
                self._volume_values(X, target)
                - self._predict(self.cn_fits_[target], volume_covariates,
                                self.volume_covariates_)
            )
        if self.thickness_targets_:
            thickness_covariates = self._covariates(X, self.thickness_covariates_)
            for target in self.thickness_targets_:
                features.append(
                    X.loc[:, self.mapping_[target]].to_numpy(dtype=float)
                    - self._predict(self.cn_fits_[target], thickness_covariates,
                                    self.thickness_covariates_)
                )
        for left_target, right_target in self.asymmetry_pairs_.values():
            left = X.loc[:, self.mapping_[left_target]].to_numpy(dtype=float)
            right = X.loc[:, self.mapping_[right_target]].to_numpy(dtype=float)
            features.append((left - right) / (left + right))
        features.extend(self._demographic_features(X))
        return np.column_stack(features)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names_, dtype=object)


ETIVAdjustedFeatures.__module__ = "oasis_analysis.morphological_model"


def load_cohort(path: Path, *, extended_data: bool, outer_folds: int,
                demographics: bool = False) -> pd.DataFrame:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        header = next(csv.reader(stream), None)
    if header is None:
        raise ValueError("Input CSV has no header.")
    duplicates = sorted(name for name, count in Counter(header).items() if count > 1)
    if duplicates:
        raise ValueError(f"Duplicate input columns: {', '.join(duplicates)}")
    mapping = EXTENDED_SOURCE_COLUMNS if extended_data else DEFAULT_SOURCE_COLUMNS
    needed = ["subject_id", "session_id", "supervised_label", *mapping.values()]
    if demographics:
        needed += [AGE_COLUMN, SEX_COLUMN]
    missing = sorted(set(needed) - set(header))
    if missing:
        raise ValueError(f"Required input columns are absent: {', '.join(missing)}")
    data = pd.read_csv(path, usecols=needed, low_memory=False,
                       dtype={"subject_id": str, "session_id": str})
    if data.empty or data[needed].isna().any().any():
        raise ValueError("Input cohort is empty or has missing required values.")
    if data["subject_id"].duplicated().any() or data["session_id"].duplicated().any():
        raise ValueError("Expected exactly one unique session per subject.")
    if set(data["supervised_label"]) != set(LABEL_TO_INT):
        raise ValueError("Input must contain CN and AD labels only.")
    for source in mapping.values():
        numeric = pd.to_numeric(data[source], errors="raise")
        if not np.isfinite(numeric).all() or (numeric <= 0).any():
            raise ValueError(f"{source} must contain finite positive measurements.")
        data[source] = numeric.astype(float)
    if demographics:
        age = pd.to_numeric(data[AGE_COLUMN], errors="raise")
        if not np.isfinite(age).all():
            raise ValueError(f"{AGE_COLUMN} must contain finite values.")
        data[AGE_COLUMN] = age.astype(float)
        sexes = set(data[SEX_COLUMN].astype(str))
        if not sexes.issubset(SEX_CATEGORIES):
            raise ValueError(f"Expected sex values F or M; found {sorted(sexes)}.")
    counts = data["supervised_label"].value_counts()
    if outer_folds < 2 or int(counts.min()) < outer_folds:
        raise ValueError("Each class needs at least one participant per outer fold.")
    return data.reset_index(drop=True)


def volume_adjustment_label(proportional: bool, adjust_age_sex: bool) -> str:
    if proportional and adjust_age_sex:
        return "proportional_then_residual_on_age_sex_cn_training_only"
    if adjust_age_sex:
        return "residual_on_etiv_age_sex_cn_training_only"
    return "proportional" if proportional else "residual_cn_training_only"


def describe_morphological_pipeline(fitted: Pipeline) -> dict:
    transformer = fitted.named_steps["morphology"]
    scaler = fitted.named_steps["zscore"]
    return {
        "cn_etiv_fits": transformer.cn_fits_,
        "feature_names": transformer.feature_names_,
        "zscore_mean": scaler.mean_.tolist(),
        "zscore_scale": scaler.scale_.tolist(),
    }


def run_model(input_path: Path, output_dir: Path, *, classifier: str = "elasticnet",
              extended_data: bool = False, asymmetry: bool = False,
              proportional: bool = False, outer_folds: int = 5,
              inner_folds: int = 3, random_state: int = 42,
              threshold: float = 0.5, bootstrap_resamples: int = 2000,
              fold_assignments: Path | None = None, adjust_age_sex: bool = False,
              include_demographics: bool = False) -> dict[str, float | int]:
    validate_evaluation_options(outer_folds, inner_folds, threshold, bootstrap_resamples)
    demographics = adjust_age_sex or include_demographics
    data = load_cohort(input_path, extended_data=extended_data, outer_folds=outer_folds,
                       demographics=demographics)
    mapping = EXTENDED_SOURCE_COLUMNS if extended_data else DEFAULT_SOURCE_COLUMNS
    feature_columns = list(mapping.values())
    if demographics:
        feature_columns += [AGE_COLUMN, SEX_COLUMN]
    X = data.loc[:, feature_columns]
    estimator, grid = classifier_and_grid(classifier, random_state)
    pipeline = Pipeline([
        ("morphology", ETIVAdjustedFeatures(
            extended_data=extended_data, asymmetry=asymmetry, proportional=proportional,
            adjust_age_sex=adjust_age_sex, include_demographics=include_demographics)),
        ("zscore", StandardScaler()),
        ("classifier", estimator),
    ])
    configuration = {
        "input": str(input_path.resolve()),
        "extended_data": extended_data, "asymmetry": asymmetry,
        "volume_adjustment": volume_adjustment_label(proportional, adjust_age_sex),
        "thickness_adjustment": (
            "residual_on_age_sex_cn_training_only" if adjust_age_sex else "none"),
        "demographic_features": [AGE_COLUMN, "male"] if include_demographics else [],
        "feature_source_columns": mapping,
    }
    return evaluate_model(
        data, X, pipeline, grid, output_dir, classifier=classifier,
        outer_folds=outer_folds, inner_folds=inner_folds, random_state=random_state,
        threshold=threshold, bootstrap_resamples=bootstrap_resamples,
        fold_assignments=fold_assignments, configuration=configuration,
        describe_pipeline=describe_morphological_pipeline,
        report=lambda message: print(message, flush=True),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True,
                        help="Filtered CN/AD CSV with original ROI measurements and eTIV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--classifier", choices=CLASSIFIERS, default="elasticnet")
    parser.add_argument("--extended-data", action="store_true")
    parser.add_argument("--asymmetry", action="store_true")
    parser.add_argument("--proportional", action="store_true")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--fold-assignments", type=Path)
    parser.add_argument(
        "--adjust-age-sex", action="store_true",
        help="CN-normative (W-score) adjustment: regress volumes on eTIV, age and sex "
             "and thickness on age and sex, fitted on CN training rows only.")
    parser.add_argument(
        "--include-demographics", action="store_true",
        help="Add age_at_mri and sex (male indicator) as model features.")
    args = parser.parse_args()
    try:
        metrics = run_model(
            args.input, args.output_dir, classifier=args.classifier,
            extended_data=args.extended_data, asymmetry=args.asymmetry,
            proportional=args.proportional, outer_folds=args.outer_folds,
            inner_folds=args.inner_folds, random_state=args.random_state,
            threshold=args.threshold, bootstrap_resamples=args.bootstrap_resamples,
            fold_assignments=args.fold_assignments,
            adjust_age_sex=args.adjust_age_sex,
            include_demographics=args.include_demographics,
        )
    except (OSError, ValueError, RuntimeError, csv.Error) as error:
        parser.exit(2, f"Error: {error}\n")
    print(f"Nested OOF AUC={metrics['roc_auc']:.3f} "
          f"(95% bootstrap CI {metrics['roc_auc_ci95_low']:.3f}-"
          f"{metrics['roc_auc_ci95_high']:.3f})")
    print(f"Results: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
