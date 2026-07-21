"""Model training: calibrated baseline plus two gradient boosting models.

Class imbalance (about 1.4% positives) is handled with scale_pos_weight
rather than resampling, keeping probabilities interpretable after the
sigmoid. Early stopping monitors average precision (PR-AUC) on the
validation window, the metric that actually matters at this imbalance;
ROC-AUC is reported but barely moves when the negative class dominates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class TrainedModel:
    name: str
    model: object
    scaler: StandardScaler | None = None

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        values = features.to_numpy(dtype=np.float64)
        if self.scaler is not None:
            values = self.scaler.transform(values)
        if isinstance(self.model, LogisticRegression):
            return self.model.predict_proba(values)[:, 1]
        if isinstance(self.model, xgb.Booster):
            return self.model.predict(xgb.DMatrix(values))
        return self.model.predict(values)


def _pos_weight(labels: np.ndarray) -> float:
    pos = labels.sum()
    return float((len(labels) - pos) / max(pos, 1))


def train_all(train_x: pd.DataFrame, train_y: np.ndarray,
              valid_x: pd.DataFrame, valid_y: np.ndarray,
              seed: int, learning_rate: float, num_boost_round: int,
              early_stopping_rounds: int) -> dict[str, TrainedModel]:
    models: dict[str, TrainedModel] = {}
    spw = _pos_weight(train_y)

    scaler = StandardScaler().fit(train_x.to_numpy(dtype=np.float64))
    logreg = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    logreg.fit(scaler.transform(train_x.to_numpy(dtype=np.float64)), train_y)
    models["logreg"] = TrainedModel("logreg", logreg, scaler)

    dtrain = xgb.DMatrix(train_x.to_numpy(dtype=np.float64), label=train_y)
    dvalid = xgb.DMatrix(valid_x.to_numpy(dtype=np.float64), label=valid_y)
    booster = xgb.train(
        {"objective": "binary:logistic", "eval_metric": "aucpr",
         "eta": learning_rate, "max_depth": 6, "subsample": 0.8,
         "colsample_bytree": 0.8, "scale_pos_weight": spw, "seed": seed},
        dtrain, num_boost_round=num_boost_round,
        evals=[(dvalid, "valid")],
        early_stopping_rounds=early_stopping_rounds, verbose_eval=False)
    models["xgboost"] = TrainedModel("xgboost", booster)

    lgbm = lgb.train(
        {"objective": "binary", "metric": "average_precision",
         "learning_rate": learning_rate, "num_leaves": 63,
         "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1,
         "scale_pos_weight": spw, "seed": seed, "verbose": -1},
        lgb.Dataset(train_x.to_numpy(dtype=np.float64), label=train_y),
        num_boost_round=num_boost_round,
        valid_sets=[lgb.Dataset(valid_x.to_numpy(dtype=np.float64), label=valid_y)],
        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
    models["lightgbm"] = TrainedModel("lightgbm", lgbm)

    for name, tm in models.items():
        scores = tm.predict_proba(valid_x)
        logger.info("model %s valid pr_auc=%.4f roc_auc=%.4f", name,
                    average_precision_score(valid_y, scores),
                    roc_auc_score(valid_y, scores))
    return models
