"""Reproduce every number and figure in the README.

    python experiments/run_all.py

Downloads system records for eight states from EPA ECHO on first run (cached
under data/), then writes results/evaluation.json and docs/figures/*.png.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pwsrisk import data, features, model

ROOT = Path(__file__).resolve().parents[1]
STATES = ["TX", "LA", "OK", "AR", "NM", "MS", "PA", "NC"]
LABELS = {"transparent": "transparent model", "benchmark": "gradient boosting",
          "rule_violation_last_year": "rule: violated last year",
          "rule_quarters_in_violation": "rule: quarters in violation"}
COLORS = {"transparent": "#1565c0", "benchmark": "#6a1b9a",
          "rule_violation_last_year": "#9e9e9e", "rule_quarters_in_violation": "#ef6c00"}


def main() -> dict:
    systems = data.load(STATES, ROOT / "data")
    X, y, info = features.build(systems)
    result = model.evaluate_by_state(X, y, info["state"])
    scores = result.pop("scores")
    truth = y.to_numpy()

    final = model.make_transparent().fit(X, y)
    table = model.coefficients(final)
    result["coefficients"] = table.round(4).to_dict("records")
    result["systems_downloaded"] = int(len(systems))
    result["violators_next_year"] = int(truth.sum())

    # How many of next year's violators are found as more systems are reviewed.
    fractions = np.linspace(0.02, 1.0, 50)
    result["capture_curve"] = {name: [model.capture_at(truth, score, f) for f in fractions]
                               for name, score in scores.items()}
    result["capture_fractions"] = fractions.tolist()

    # Systems with a clean two-year record that still violated: where a rule has nothing to go on.
    clean = ((X["violations_recent_year"] + X["violations_earlier_year"]) == 0).to_numpy()
    # Give the models their best chance: refit on clean-record systems only.
    only_clean = model.evaluate_by_state(X[clean].reset_index(drop=True),
                                         y[clean].reset_index(drop=True),
                                         info["state"][clean].reset_index(drop=True))
    result["clean_record"] = {
        "systems": int(clean.sum()), "violated_next_year": int(truth[clean].sum()),
        "violation_rate": float(truth[clean].mean()),
        "share_of_all_violators": float(truth[clean].sum() / truth.sum()),
        "auc_full_model_on_clean_systems":
            model.metrics(truth[clean], scores["transparent"][clean])["auc"],
        "auc_transparent_refit_on_clean": only_clean["overall"]["transparent"]["auc"],
        "auc_benchmark_refit_on_clean": only_clean["overall"]["benchmark"]["auc"],
    }

    # Three worked explanations: highest risk, a mid-risk system, and a low-risk one.
    probability = final.predict_proba(X)[:, 1]
    order = np.argsort(probability)
    picks = {"highest": int(order[-1]), "middle": int(order[len(order) // 2]),
             "lowest": int(order[0])}
    result["examples"] = {}
    for label, row in picks.items():
        exp = model.explain(final, X, row, info.loc[row, "pwsid"])
        result["examples"][label] = {
            "pwsid": info.loc[row, "pwsid"], "state": info.loc[row, "state"],
            "history_known": info.loc[row, "history"][:features.KNOWN],
            "history_following": info.loc[row, "history"][features.KNOWN:features.KNOWN + 4],
            "text": exp.text()}

    figures = ROOT / "docs" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    ax = axes[0]
    for name, curve in result["capture_curve"].items():
        ax.plot(fractions * 100, np.array(curve) * 100, color=COLORS[name], label=LABELS[name],
                linewidth=2 if name == "transparent" else 1.4)
    ax.plot([0, 100], [0, 100], color="#bdbdbd", linestyle=":", label="no information")
    ax.set_xlabel("systems reviewed, highest risk first (%)")
    ax.set_ylabel("next-year violators found (%)")
    ax.set_title("Held-out states")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1]
    cal = result["calibration"]
    ax.plot([c["predicted"] for c in cal], [c["observed"] for c in cal], marker="o",
            color=COLORS["transparent"])
    ax.plot([0, 1], [0, 1], color="#bdbdbd", linestyle=":")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed share that violated")
    ax.set_title("Calibration, transparent model")
    ax = axes[2]
    shown = table.iloc[::-1]
    ax.barh(shown["meaning"], shown["log_odds_per_sd"],
            color=np.where(shown["log_odds_per_sd"] > 0, "#c62828", "#2e7d32"))
    ax.axvline(0, color="#424242", linewidth=0.8)
    ax.set_xlabel("log-odds per standard deviation")
    ax.set_title("The whole model")
    ax.tick_params(axis="y", labelsize=8)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.savefig(figures / "evaluation.png", dpi=150)
    plt.close(fig)

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "evaluation.json").write_text(json.dumps(result, indent=2),
                                                      encoding="utf-8")
    return result


if __name__ == "__main__":
    out = main()
    brief = {k: out[k] for k in ("systems_downloaded", "systems", "base_rate", "violators_next_year",
                                 "overall", "auc_by_state", "clean_record")}
    print(json.dumps(brief, indent=1))
    for example in out["examples"].values():
        print(example["history_known"], "|", example["history_following"])
        print(example["text"])
    for row in out["coefficients"]:
        print(f"{row['log_odds_per_sd']:+.3f}  {row['meaning']}")
