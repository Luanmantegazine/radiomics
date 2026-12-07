"""Regression checks for predictor isolation and per-fold radiomic preprocessing."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load

from oasis_analysis.radiomics_model import SpearmanFilter, load_radiomic_sessions, run_model


INTENSITY = "original_firstorder_Entropy_left"
EMPTY_TEXTURE = "original_glcm_Contrast_left"
KEYS = ["subject_id", "session_id", "supervised_label"]


class RadiomicsModelTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.input = root / "clinical_radiomics.csv"
        self.folds = root / "fold_assignments.csv"
        self.output = root / "results"

    def test_target_rois_include_legacy_hippocampal_aggregates_and_selected_cortices(self) -> None:
        target = [
            INTENSITY,
            "original_firstorder_Entropy_asymmetry",
            "original_glcm_Contrast_left_amygdala",
            "original_glcm_Contrast_right_entorhinal",
            "original_glcm_Contrast_left_parahippocampal",
        ]
        other = "original_glcm_Contrast_left_fusiform"
        shape = "original_shape_MeshVolume_right_amygdala"
        session = {"subject_id": "A", "session_id": "A1", "supervised_label": "CN",
                   "clinical_mri_gap_days": 1}
        data = pd.DataFrame([{**session, **dict.fromkeys([*target, other, shape], 1.0)}])
        data.to_csv(self.input, index=False)
        _, full_features = load_radiomic_sessions(self.input)
        _, restricted_features = load_radiomic_sessions(self.input, target_rois=True)
        self.assertEqual(full_features, [*target, other])
        self.assertEqual(restricted_features, target)
        selected, intensity_only = load_radiomic_sessions(self.input, feature_families=("firstorder",))
        self.assertEqual(intensity_only, target[:2])
        self.assertNotIn(other, selected.columns)
        with self.assertRaisesRegex(ValueError, "ngtdm"):
            load_radiomic_sessions(self.input, feature_families=("glcm", "ngtdm"))

        data.drop(columns=target[-1]).to_csv(self.input, index=False)
        with self.assertRaisesRegex(ValueError, "parahippocampal"):
            load_radiomic_sessions(self.input, target_rois=True)

    def test_spearman_filter_keeps_first_representative_and_reuses_training_mask(self) -> None:
        train = np.array([
            [1, 9, 1, 0],
            [2, 8, 4, 1],
            [3, 7, 9, 0],
            [4, 6, 16, 1],
            [5, 5, 25, 0],
            [6, 4, 36, 1],
        ])
        selector = SpearmanFilter().fit(train)
        np.testing.assert_array_equal(selector.get_support(), [True, False, False, True])
        np.testing.assert_array_equal(selector.representative_, [-1, 0, 0, -1])
        np.testing.assert_allclose(selector.correlation_[1:3], [1, 1])
        validation = np.array([[7, 20, 12, 1], [8, 1, -5, 0]])
        np.testing.assert_array_equal(selector.transform(validation), validation[:, [0, 3]])

    def test_selected_cohort_and_fold_specific_preprocessing(self) -> None:
        constant_regions = [
            "original_glcm_Contrast_left_amygdala",
            "original_glcm_Contrast_right_entorhinal",
            "original_glcm_Contrast_left_parahippocampal",
        ]
        cohort = pd.DataFrame({
            "subject_id": [f"subject_{i:02d}" for i in range(24)],
            "session_id": [f"session_{i:02d}" for i in range(24)],
            "supervised_label": ["CN", "AD"] * 12,
            "clinical_mri_gap_days": 1,
            "training_eligible": True,
            "age_at_mri": np.arange(24) + 60,
            "original_shape_MeshVolume_left": np.arange(24) + 20,
            "mask_volume_mm3_left": np.arange(24) + 25,
            INTENSITY: np.arange(24, dtype=float),
            EMPTY_TEXTURE: np.nan,
            **dict.fromkeys(constant_regions, 1.0),
            "original_glcm_Contrast_left_fusiform": np.arange(24),
        })
        cohort.loc[1, INTENSITY] = np.nan
        past_visit = cohort.iloc[[0]].assign(
            session_id="older_session", clinical_mri_gap_days=-10,
        )
        pd.concat([cohort, past_visit], ignore_index=True).to_csv(self.input, index=False)
        validation_folds = np.tile(np.repeat([1, 2, 3], 2), 4)
        cohort[KEYS].assign(validation_fold=validation_folds).to_csv(self.folds, index=False)

        metrics = run_model(
            self.input, self.output, outer_folds=3, inner_folds=2,
            bootstrap_resamples=100, fold_assignments=self.folds,
        )

        config = json.loads((self.output / "run_config.json").read_text())
        self.assertEqual(metrics["participants"], 24)
        self.assertTrue(config["target_rois"])
        predictors = [INTENSITY, EMPTY_TEXTURE, *constant_regions]
        self.assertEqual(config["feature_source_columns"], predictors)
        excluded = pd.read_csv(self.output / "excluded_sessions.csv")
        self.assertEqual(excluded["exclusion_reason"].tolist(), ["additional_session"])
        oof = pd.read_csv(self.output / "oof_predictions.csv")
        np.testing.assert_array_equal(oof["fold"], validation_folds)
        inner_folds = pd.read_csv(self.output / "inner_fold_assignments.csv")
        for fold in range(1, 4):
            training = cohort.loc[validation_folds != fold]
            audited = inner_folds.loc[inner_folds["outer_fold"] == fold]
            self.assertEqual(len(audited), len(training))
            self.assertEqual(set(audited["session_id"]), set(training["session_id"]))
            detail = config["fold_details"][fold - 1]
            self.assertEqual(detail["feature_names"], [INTENSITY])
            self.assertEqual(detail["removed_constant_features"], [EMPTY_TEXTURE, *constant_regions])
            self.assertEqual(detail["imputation_medians"][INTENSITY], training[INTENSITY].median())
            pipeline = load(self.output / f"fold_{fold:02d}_model.joblib")
            validation = cohort.loc[validation_folds == fold, predictors]
            np.testing.assert_allclose(
                pipeline.predict_proba(validation)[:, 1],
                oof.loc[oof["fold"] == fold, "probability_ad"],
            )


if __name__ == "__main__":
    unittest.main()
