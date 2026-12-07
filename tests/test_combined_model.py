"""Checks for matching modalities and fitting both branches within each fold."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import load
from sklearn.metrics import roc_auc_score

from oasis_analysis.combined_model import align_morphometry, run_model
from oasis_analysis.prepare_morphological_features import EXTENDED_SOURCE_COLUMNS


class CombinedModelTests(unittest.TestCase):
    def test_session_and_label_conflicts_are_written_before_the_join_is_rejected(self) -> None:
        cohort = pd.DataFrame({
            "subject_id": ["A", "B"],
            "session_id": ["A1", "B1"],
            "supervised_label": ["CN", "AD"],
        })
        morphology = cohort.assign(session_id=["A1", "B2"], supervised_label=["AD", "AD"])
        with tempfile.TemporaryDirectory() as directory:
            audit_path = Path(directory) / "join.csv"
            with self.assertRaisesRegex(ValueError, "2 unmatched session pairs, 1 label conflicts"):
                align_morphometry(cohort, morphology, audit_path)
            audit = pd.read_csv(audit_path)
            self.assertEqual(set(audit["input_presence"]), {"both", "left_only", "right_only"})
            self.assertEqual(audit.loc[audit["label_conflict"], "subject_id"].tolist(), ["A"])

    def test_fitted_branches_use_matched_outer_training_rows(self) -> None:
        index = np.arange(24)
        cohort = pd.DataFrame({
            "subject_id": [f"participant{i:02d}" for i in index],
            "session_id": [f"session{i:02d}" for i in index],
            "supervised_label": ["CN", "AD"] * 12,
        })
        features = {
            "original_firstorder_Entropy_left": index.astype(float),
            "original_glcm_Contrast_left_amygdala": index % 5,
            "original_glcm_Contrast_left_entorhinal": index % 3,
            "original_glcm_Contrast_left_parahippocampal": index % 7,
        }
        radiomics = cohort.assign(clinical_mri_gap_days=1, **features)
        etiv = 1_100_000 + index * 8000
        measurements = {}
        for position, (target, source) in enumerate(EXTENDED_SOURCE_COLUMNS.items()):
            if target == "etiv_mm3":
                measurements[source] = etiv
            elif target.endswith("_thickness_mm"):
                measurements[source] = 2.0 + (index % 4) / 20
            else:
                measurements[source] = 0.003 * etiv + position * 10 + (index % 3) * 12
        morphology = cohort.assign(**measurements)
        folds = np.tile(np.repeat([1, 2, 3], 2), 4)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            radiomics.to_csv(root / "radiomics.csv", index=False)
            morphology.iloc[::-1].to_csv(root / "morphometry.csv", index=False)
            cohort.assign(validation_fold=folds).to_csv(root / "folds.csv", index=False)
            output = root / "results"
            metrics = run_model(
                root / "radiomics.csv", root / "morphometry.csv", output,
                outer_folds=3, inner_folds=2, bootstrap_resamples=100,
                fold_assignments=root / "folds.csv",
            )
            self.assertEqual(metrics["participants"], 24)
            oof = pd.read_csv(output / "oof_predictions.csv")
            np.testing.assert_array_equal(oof["fold"], folds)
            config = json.loads((output / "run_config.json").read_text())
            self.assertEqual(config["fusion"], "late")
            for detail in config["fold_details"]:
                fold = detail["fold"]
                training = folds != fold
                cn = training & cohort["supervised_label"].eq("CN").to_numpy()
                feature = "original_firstorder_Entropy_left"
                self.assertEqual(detail["radiomics"]["imputation_medians"][feature], np.median(index[training]))
                self.assertEqual(len(detail["morphology"]["feature_names"]), 15)
                fit = detail["morphology"]["cn_etiv_fits"]["left_hippocampus_mm3"]
                self.assertEqual(fit["cn_training_rows"], int(cn.sum()))
                expected_slope = np.polyfit(etiv[cn], measurements[EXTENDED_SOURCE_COLUMNS["left_hippocampus_mm3"]][cn], 1)[0]
                self.assertAlmostEqual(fit["slope"], expected_slope)
                model = load(output / f"fold_{fold:02d}_model.joblib")
                X = pd.concat([radiomics[list(features)], morphology[list(measurements)]], axis=1)
                weight = detail["best_params"]["radiomics_weight"]
                held_out = oof.loc[~training]
                np.testing.assert_allclose(
                    held_out["probability_ad"],
                    weight * held_out["probability_ad_radiomics"]
                    + (1 - weight) * held_out["probability_ad_morphology"],
                )
                np.testing.assert_allclose(
                    model.predict_proba(X.loc[~training])[:, 1],
                    held_out["probability_ad"],
                )
                inner = pd.read_csv(output / f"fold_{fold:02d}_inner_predictions.csv")
                self.assertCountEqual(inner["session_id"], cohort.loc[training, "session_id"])
                inner_search = pd.read_csv(output / f"fold_{fold:02d}_inner_search.csv")
                self.assertEqual(inner_search["radiomics_weight"].tolist(), [i / 10 for i in range(11)])
                mean_aucs = [
                    np.mean([
                        roc_auc_score(
                            rows["supervised_label"].eq("AD"),
                            candidate * rows["probability_ad_radiomics"]
                            + (1 - candidate) * rows["probability_ad_morphology"],
                        )
                        for _, rows in inner.groupby("inner_validation_fold")
                    ])
                    for candidate in inner_search["radiomics_weight"]
                ]
                # CSV serialization can round ties between individual prediction scores.
                np.testing.assert_allclose(
                    inner_search["mean_test_score"], mean_aucs, atol=1e-12,
                )
                self.assertEqual(weight, inner_search.loc[inner_search["mean_test_score"].idxmax(), "radiomics_weight"])

            early = root / "early"
            run_model(
                root / "radiomics.csv", root / "morphometry.csv", early,
                outer_folds=3, inner_folds=2, bootstrap_resamples=100,
                fold_assignments=root / "folds.csv", fusion="early",
            )
            early_config = json.loads((early / "run_config.json").read_text())
            self.assertEqual(early_config["fusion"], "early")
            self.assertEqual(set(load(early / "fold_01_model.joblib").named_steps), {"features", "classifier"})


if __name__ == "__main__":
    unittest.main()
