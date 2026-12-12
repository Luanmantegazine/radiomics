"""Fit and audit a weighted average of independent imaging classifiers."""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline

from oasis_analysis._model_evaluation import FittedFold, search_classifier, search_table


@dataclass
class ProbabilityBlend:
    radiomics: Pipeline
    morphology: Pipeline
    radiomic_columns: list[str]
    morphology_columns: list[str]
    radiomics_weight: float = 0.0

    def score(self, X: pd.DataFrame) -> pd.DataFrame:
        radiomics = self.radiomics.predict_proba(X.loc[:, self.radiomic_columns])[:, 1]
        morphology = self.morphology.predict_proba(X.loc[:, self.morphology_columns])[:, 1]
        return pd.DataFrame({
            "probability_ad": blend(radiomics, morphology, self.radiomics_weight),
            "probability_ad_radiomics": radiomics,
            "probability_ad_morphology": morphology,
        })

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        probability = self.score(X)["probability_ad"].to_numpy()
        return np.column_stack([1 - probability, probability])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def blend(radiomics: np.ndarray, morphology: np.ndarray, weight: float) -> np.ndarray:
    return weight * radiomics + (1 - weight) * morphology


def fit_late_fusion_fold(model: ProbabilityBlend, grid, X, y, inner_splits, classifier) -> FittedFold:
    searches = {}
    predictions = {}
    search_tables = []
    branches = (
        ("radiomics", model.radiomics, model.radiomic_columns),
        ("morphology", model.morphology, model.morphology_columns),
    )
    for name, pipeline, columns in branches:
        branch_X = X.loc[:, columns]
        search = search_classifier(pipeline, grid["base_classifier_grid"], branch_X, y, inner_splits, classifier)
        searches[name] = search
        predictions[name] = cross_val_predict(
            search.best_estimator_, branch_X, y, cv=inner_splits, method="predict_proba",
        )[:, 1]
        search_tables.append(search_table(search).assign(branch=name))

    trials = []
    for weight in grid["radiomics_weight"]:
        score = blend(predictions["radiomics"], predictions["morphology"], weight)
        aucs = [roc_auc_score(y[validation], score[validation]) for _, validation in inner_splits]
        trials.append({
            "radiomics_weight": weight,
            "morphology_weight": 1 - weight,
            **{f"split{i}_test_score": auc for i, auc in enumerate(aucs)},
            "mean_test_score": float(np.mean(aucs)),
            "std_test_score": float(np.std(aucs)),
        })
    weight_search = pd.DataFrame(trials)
    weight_search["rank_test_score"] = weight_search["mean_test_score"].rank(
        ascending=False, method="min",
    ).astype(int)
    # Candidate weights are ascending, so exact ties favor morphology.
    best = trials[int(weight_search["mean_test_score"].idxmax())]
    weight = best["radiomics_weight"]
    fitted = replace(
        model, radiomics=searches["radiomics"].best_estimator_,
        morphology=searches["morphology"].best_estimator_, radiomics_weight=weight,
    )
    inner_fold = np.empty(len(y), dtype=int)
    for number, (_, validation) in enumerate(inner_splits, start=1):
        inner_fold[validation] = number
    return FittedFold(
        fitted, weight_search,
        best_params={
            "radiomics_weight": weight,
            "morphology_weight": best["morphology_weight"],
            **{name: search.best_params_ for name, search in searches.items()},
        },
        inner_best_auc=best["mean_test_score"],
        details={"branch_inner_best_auc": {name: float(search.best_score_) for name, search in searches.items()}},
        branch_search=pd.concat(search_tables, ignore_index=True),
        inner_predictions=pd.DataFrame({
            "inner_validation_fold": inner_fold,
            "probability_ad_radiomics": predictions["radiomics"],
            "probability_ad_morphology": predictions["morphology"],
            "probability_ad": blend(predictions["radiomics"], predictions["morphology"], weight),
        }),
    )
