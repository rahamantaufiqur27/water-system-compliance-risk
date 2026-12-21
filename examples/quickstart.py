"""Quickstart: the pwsrisk pipeline on synthetic records.

    python examples/quickstart.py

Runs offline and writes nothing. The records are synthetic: invented water
systems in three invented states, generated from a fixed seed. The printed
numbers show what each function returns and mean nothing about real systems.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from pwsrisk import data, features, model


def synthetic_csv(n: int = 600, seed: int = 0) -> str:
    """Synthetic records in the column layout of an ECHO download."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        state = ("AA", "BB", "CC")[i % 3]
        rate = 0.5 if rng.random() < 0.25 else 0.04   # a quarter of systems violate habitually
        history = "".join(rng.choice(["V", "S"], p=[0.8, 0.2]) if rng.random() < rate
                          else rng.choice(["_", "U"], p=[0.97, 0.03]) for _ in range(12))
        rows.append({
            "PWSName": f"Synthetic system {i}", "PWSId": f"{state}{i:07d}", "StateCode": state,
            "PWSTypeCode": rng.choice(["CWS", "TNCWS", "NTNCWS"]),
            "PrimarySourceCode": rng.choice(["GW", "SW", "SWP", "GWP", "GU"]),
            "PopulationServedCount": int(10 ** rng.uniform(1.5, 5)),
            "PWSActivityCode": "A", "OwnerTypeCode": rng.choice(["P", "L"]),
            "SDWA3yrComplQtrsHistory": history,
        })
    return pd.DataFrame(rows).to_csv(index=False)


def main() -> None:
    # 1. Records -> feature table, target, identifying columns.
    systems = data.parse(synthetic_csv())
    X, y, info = features.build(systems)
    print(f"Synthetic systems with usable history: {len(X)} of {len(systems)}")
    print(f"Share in noncompliance in quarters 9 to 12: {y.mean():.3f}")

    # 2. How one twelve-quarter history is split into features and target.
    history = "__VV_S_V" + "__V_"
    print(f"\nHistory {history[:8]} | {history[8:]}")
    for name, value in features.history_features(history).items():
        print(f"  {name}: {value:.0f}")
    print(f"  target: {features.target(history):.0f}")

    # 3. Leave-one-state-out evaluation of both models and both rules.
    result = model.evaluate_by_state(X, y, info["state"])
    print("\nHeld-out states: AUC, share of violators found in top 20%")
    for name, scores in result["overall"].items():
        print(f"  {name:<27} {scores['auc']:.3f}  {scores['capture_top_20pct']:.3f}")
    print(f"  Brier score, transparent model: {result['overall']['transparent']['brier']:.3f}")
    held_out = result["scores"]["transparent"]
    print(f"  transparent model, top 30%: {model.capture_at(y.to_numpy(), held_out, 0.30):.3f}")

    # 4. Fit the transparent model on all records and read it.
    fitted = model.make_transparent().fit(X, y)
    print("\nLargest coefficients (log-odds per standard deviation)")
    for row in model.coefficients(fitted).head(4).itertuples():
        print(f"  {row.log_odds_per_sd:+.3f}  {row.meaning}")

    # 5. Explain one score and confirm that the terms add up to it.
    top = int(fitted.predict_proba(X)[:, 1].argmax())
    explanation = model.explain(fitted, X, top, info.loc[top, "pwsid"])
    print("\nExplanation for the highest-scoring synthetic system")
    print(explanation.text())
    intercept = fitted.named_steps["logisticregression"].intercept_[0]
    print(f"  terms + intercept = {explanation.contributions.sum() + intercept:.6f}")
    print(f"  model log-odds    = {fitted.decision_function(X.iloc[[top]])[0]:.6f}")


if __name__ == "__main__":
    main()
