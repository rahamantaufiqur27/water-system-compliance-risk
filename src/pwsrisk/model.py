"""The risk model, its explanations, and how it is evaluated.

The primary model is a logistic regression. That is a deliberate choice: its
prediction is a sum of one term per feature, so the reason for any score can
be written out exactly, checked by hand, and defended to the system it was
about. A gradient-boosted model is fitted alongside purely as a benchmark, to
show how much accuracy the transparent model gives up.

Explanations
    For a logistic model, log-odds = intercept + sum_j coef_j * z_j, where
    z_j is the standardized feature. ``explain`` reports each term
    coef_j * z_j. The terms are measured from the average system, so they sum
    exactly to the difference between this system's log-odds and the
    average system's. Nothing is approximated.

Evaluation
    Each state is held out in turn and scored by a model trained on the
    others, which tests whether the model travels to a state it has not seen.
    Two rules a regulator could apply without a model are scored the same way:
    "was in violation last year" and "rank by quarters in violation".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import DESCRIPTIONS, FEATURES


def make_transparent() -> Pipeline:
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def make_benchmark(seed: int = 0) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.06, max_iter=300,
                                          random_state=seed)


def capture_at(y_true: np.ndarray, score: np.ndarray, fraction: float) -> float:
    """Share of all next-year violators found in the top ``fraction`` of systems by score."""
    n = max(1, int(round(fraction * len(score))))
    # break ties at random but reproducibly, so coarse scores are not flattered by row order
    order = np.lexsort((np.random.default_rng(0).random(len(score)), -score))
    return float(y_true[order[:n]].sum() / max(y_true.sum(), 1))


def metrics(y_true, score) -> dict:
    y_true, score = np.asarray(y_true, dtype=float), np.asarray(score, dtype=float)
    return {
        "auc": float(roc_auc_score(y_true, score)),
        "average_precision": float(average_precision_score(y_true, score)),
        "capture_top_10pct": capture_at(y_true, score, 0.10),
        "capture_top_20pct": capture_at(y_true, score, 0.20),
    }


def evaluate_by_state(X: pd.DataFrame, y: pd.Series, states: pd.Series, seed: int = 0) -> dict:
    """Leave-one-state-out evaluation of both models and both rule-based baselines."""
    states = states.reset_index(drop=True)
    names = sorted(states.unique())
    if len(names) < 2:
        raise ValueError("need at least two states to hold one out")
    out_of_state = {"transparent": np.zeros(len(X)), "benchmark": np.zeros(len(X))}
    for held_out in names:
        test = (states == held_out).to_numpy()
        for key, model in (("transparent", make_transparent()), ("benchmark", make_benchmark(seed))):
            model.fit(X[~test], y[~test])
            out_of_state[key][test] = model.predict_proba(X[test])[:, 1]
    scores = {
        **out_of_state,
        "rule_violation_last_year": (X["violations_recent_year"] > 0).to_numpy(dtype=float),
        "rule_quarters_in_violation": (X["violations_recent_year"]
                                       + X["violations_earlier_year"]).to_numpy(),
    }
    truth = y.to_numpy()
    overall = {name: metrics(truth, score) for name, score in scores.items()}
    for key in ("transparent", "benchmark"):
        overall[key]["brier"] = float(brier_score_loss(truth, scores[key]))
    by_state = {}
    for name in names:
        mask = (states == name).to_numpy()
        if truth[mask].min() == truth[mask].max():
            continue
        by_state[name] = {"systems": int(mask.sum()), "base_rate": float(truth[mask].mean()),
                          **{key: metrics(truth[mask], score[mask])["auc"]
                             for key, score in scores.items()}}
    return {
        "systems": int(len(X)), "states": names, "base_rate": float(truth.mean()),
        "overall": overall, "auc_by_state": by_state,
        "calibration": calibration(truth, scores["transparent"]),
        "scores": scores,
    }


def calibration(y_true: np.ndarray, probability: np.ndarray, bins: int = 10) -> list[dict]:
    """Predicted against observed violation rate, in equal-count groups."""
    frame = pd.DataFrame({"y": y_true, "p": probability}).sort_values("p")
    out = []
    for rows in np.array_split(np.arange(len(frame)), bins):
        if len(rows):
            group = frame.iloc[rows]
            out.append({"predicted": float(group["p"].mean()),
                        "observed": float(group["y"].mean()), "systems": int(len(group))})
    return out


@dataclass
class Explanation:
    pwsid: str
    probability: float
    average_probability: float
    contributions: pd.Series      # log-odds, one per feature, largest magnitude first
    values: pd.Series             # the system's raw feature values

    def text(self, top: int = 4) -> str:
        lines = [f"{self.pwsid}: {self.probability:.0%} estimated chance of noncompliance in the "
                 f"coming year (average system: {self.average_probability:.0%})."]
        shown = self.contributions[self.contributions.abs() > 0.02].head(top)
        for name, value in shown.items():
            raw = self.values[name]
            if name == "log10_population":
                detail = f"serves about {10 ** raw - 1:,.0f} people"
            elif name in ("violations_recent_year", "violations_earlier_year",
                          "quarters_significant", "quarters_undetermined"):
                detail = f"{DESCRIPTIONS[name]}: {raw:.0f}"
            else:
                detail = f"{DESCRIPTIONS[name]}: {'yes' if raw else 'no'}"
            lines.append(f"  {'raises' if value > 0 else 'lowers'} risk  {value:+.2f}  {detail}")
        return "\n".join(lines)


def explain(model: Pipeline, X: pd.DataFrame, row: int, pwsid: str = "") -> Explanation:
    """Exact additive explanation of one prediction of the transparent model."""
    scaler, logistic = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    values = X.iloc[row]
    z = (values.to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    terms = pd.Series(logistic.coef_[0] * z, index=FEATURES)
    probability = float(model.predict_proba(X.iloc[[row]])[0, 1])
    average = float(1.0 / (1.0 + np.exp(-logistic.intercept_[0])))
    order = terms.abs().sort_values(ascending=False).index
    return Explanation(pwsid, probability, average, terms[order], values)


def coefficients(model: Pipeline) -> pd.DataFrame:
    """The whole model on one page: effect of one standard deviation of each feature."""
    scaler, logistic = model.named_steps["standardscaler"], model.named_steps["logisticregression"]
    frame = pd.DataFrame({
        "feature": FEATURES,
        "meaning": [DESCRIPTIONS[f] for f in FEATURES],
        "log_odds_per_sd": logistic.coef_[0],
        "odds_ratio_per_sd": np.exp(logistic.coef_[0]),
        "sd": scaler.scale_,
    })
    return frame.reindex(frame["log_odds_per_sd"].abs().sort_values(ascending=False).index)
