#!/usr/bin/env python3
"""Evaluate a CN/AD model that combines intensity, texture and morphometry."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oasis_analysis._late_fusion import ProbabilityBlend, fit_late_fusion_fold
from oasis_analysis._model_evaluation import (
    CLASSIFIERS,
    PARTICIPANT_COLUMNS,
    classifier_and_grid,
    evaluate_model,
    fit_classifier_fold,
    predict_classifier_fold,
    run_logged_cli,
    validate_evaluation_options,
)
from oasis_analysis.demographic_baseline import sha256
from oasis_analysis.morphological_model import (
    ETIVAdjustedFeatures,
    describe_morphological_pipeline,
    load_cohort,
    volume_adjustment_label,
)
from oasis_analysis.prepare_morphological_features import EXTENDED_SOURCE_COLUMNS
from oasis_analysis.radiomics_model import (
    TARGET_REGIONS,
    default_radiomics_input,
    describe_radiomic_preprocessing,
    prepare_radiomic_cohort,
    radiomic_preprocessing,
)


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "output/combined_model"
MORPHOLOGY_WEIGHTS = (1.0, 2.0, 4.0)
RADIO_PROBABILITY_WEIGHTS = tuple(i / 10 for i in range(11))
LOGGER = logging.getLogger(__name__)


def align_morphometry(cohort: pd.DataFrame, morphology: pd.DataFrame, audit_path: Path) -> pd.DataFrame:
    """Require matching participants, sessions and labels, preserving radiomic row order."""
    keys = PARTICIPANT_COLUMNS[:2]
    audit = cohort[PARTICIPANT_COLUMNS].merge(
        morphology[PARTICIPANT_COLUMNS], on=keys, how="outer", validate="one_to_one",
        indicator="input_presence", suffixes=("_radiomics", "_morphology"),
    )
    matched = audit["input_presence"].eq("both")
    disagree = matched & audit["supervised_label_radiomics"].ne(audit["supervised_label_morphology"])
    audit["label_conflict"] = disagree
    audit.to_csv(audit_path, index=False)
    if not matched.all() or disagree.any():
        raise ValueError(
            f"The modality cohorts must match exactly: {(~matched).sum()} unmatched session pairs, "
            f"{disagree.sum()} label conflicts. See {audit_path}."
        )
    ordered_keys = pd.MultiIndex.from_frame(cohort[keys])
    return morphology.set_index(keys).loc[ordered_keys, list(EXTENDED_SOURCE_COLUMNS.values())].reset_index(drop=True)


def describe_combined_pipeline(fitted: Pipeline) -> dict:
    branches = fitted.named_steps["features"].named_transformers_
    return {
        "radiomics": describe_radiomic_preprocessing(branches["radiomics"]),
        "morphology": describe_morphological_pipeline(branches["morphology"]),
    }


def describe_probability_blend(fitted: ProbabilityBlend) -> dict:
    return {
        "radiomics": describe_radiomic_preprocessing(fitted.radiomics.named_steps["radiomics"]),
        "morphology": describe_morphological_pipeline(fitted.morphology),
    }


def run_model(
    radiomics_input: Path, morphology_input: Path, run_dir: Path, *,
    classifier: str = "elasticnet", outer_folds: int = 5, inner_folds: int = 3,
    random_state: int = 42, threshold: float = 0.5, bootstrap_resamples: int = 2000,
    fold_assignments: Path | None = None,
    fusion: str = "late",
) -> dict[str, float | int]:
    validate_evaluation_options(outer_folds, inner_folds, threshold, bootstrap_resamples)
    if fusion not in ("late", "early"):
        raise ValueError("fusion must be late or early.")
    source_hashes = {
        "radiomics_input_sha256": sha256(radiomics_input),
        "morphology_input_sha256": sha256(morphology_input),
        "fold_assignments_sha256": sha256(fold_assignments) if fold_assignments else None,
    }
    LOGGER.info("Input fingerprints %s", source_hashes)
    cohort, radiomics, counts = prepare_radiomic_cohort(radiomics_input, run_dir, target_rois=True)
    morphology = load_cohort(morphology_input, extended_data=True, outer_folds=outer_folds)
    morphometry = align_morphometry(cohort, morphology, run_dir / "modality_join.csv")
    LOGGER.info("Matched %d participant/session pairs with identical CN/AD labels", len(cohort))
    X = pd.concat([radiomics, morphometry], axis=1, verify_integrity=True)

    radiomic_columns = radiomics.columns.tolist()
    morphology_columns = morphometry.columns.tolist()
    radiomic_steps = radiomic_preprocessing()
    morphology_steps = [
        ("morphology", ETIVAdjustedFeatures(extended_data=True, asymmetry=True)),
        ("zscore", StandardScaler()),
    ]
    estimator, grid = classifier_and_grid(classifier, random_state)
    if fusion == "late":
        pipeline = ProbabilityBlend(
            Pipeline([("radiomics", radiomic_steps), ("classifier", clone(estimator))]),
            Pipeline([*morphology_steps, ("classifier", estimator)]),
            radiomic_columns, morphology_columns,
        )
        grid = {"base_classifier_grid": grid, "radiomics_weight": list(RADIO_PROBABILITY_WEIGHTS)}
        fit_fold, predict_fold, describe_pipeline = (
            fit_late_fusion_fold, ProbabilityBlend.score, describe_probability_blend,
        )
    else:
        features = ColumnTransformer([
            ("radiomics", radiomic_steps, radiomic_columns),
            ("morphology", Pipeline(morphology_steps), morphology_columns),
        ])
        grid["features__transformer_weights"] = [
            {"radiomics": 1.0, "morphology": weight} for weight in MORPHOLOGY_WEIGHTS
        ]
        pipeline = Pipeline([("features", features), ("classifier", estimator)])
        fit_fold, predict_fold, describe_pipeline = (
            fit_classifier_fold, predict_classifier_fold, describe_combined_pipeline,
        )
    LOGGER.info("Inner search grid for %s fusion %s", fusion, grid)
    return evaluate_model(
        cohort, X, pipeline, grid, run_dir, classifier=classifier,
        outer_folds=outer_folds, inner_folds=inner_folds, random_state=random_state,
        threshold=threshold, bootstrap_resamples=bootstrap_resamples,
        fold_assignments=fold_assignments, describe_pipeline=describe_pipeline,
        fit_fold=fit_fold, predict_fold=predict_fold,
        report=LOGGER.info, configuration={
            "radiomics_input": str(radiomics_input.resolve()),
            "morphology_input": str(morphology_input.resolve()),
            **source_hashes,
            "cohort_counts": counts,
            "radiomics_regions": TARGET_REGIONS,
            "radiomic_columns": radiomic_columns,
            "fusion": fusion,
            "radiomics_correlation_threshold": None,
            "morphology_columns": EXTENDED_SOURCE_COLUMNS,
            "extended_morphometry": True,
            "asymmetry": True,
            "volume_adjustment": volume_adjustment_label(False, False),
            "demographic_features": [],
        },
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--radiomics-input", type=Path, default=default_radiomics_input(),
                        help="Wide, labeled radiomic session CSV.")
    parser.add_argument("--morphology-input", type=Path, required=True,
                        help="Filtered CN/AD CSV with original FreeSurfer volumes, thickness and eTIV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--classifier", choices=CLASSIFIERS, default="elasticnet")
    parser.add_argument("--fusion", choices=("late", "early"), default="late",
                        help="Blend probabilities (default) or concatenate predictor blocks.")
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--fold-assignments", type=Path)
    args = parser.parse_args()
    return run_logged_cli(
        args.output_dir,
        {"radiomics_input": args.radiomics_input, "morphology_input": args.morphology_input},
        args.classifier,
        lambda run_dir: run_model(
            args.radiomics_input, args.morphology_input, run_dir, classifier=args.classifier,
            outer_folds=args.outer_folds, inner_folds=args.inner_folds,
            random_state=args.random_state, threshold=args.threshold,
            bootstrap_resamples=args.bootstrap_resamples, fold_assignments=args.fold_assignments,
            fusion=args.fusion,
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
