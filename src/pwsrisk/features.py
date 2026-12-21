"""Turn system records into model inputs and a prediction target.

The twelve official quarters of compliance history are split in two:

    quarters 1-8    what was known        -> features
    quarters 9-12   the year that followed -> target

The target is 1 when the system was in noncompliance (``V`` or ``S``) in any
of quarters 9 to 12. Nothing from those quarters, and no ECHO field that
summarizes the whole three years, is used as a feature. That rules out the
obvious leaks: the count of quarters in violation, the current-violation
flag, the serious-violator flag.

Every feature is something a regulator already has on file and could check by
hand.

The history features are kept few and non-overlapping on purpose. An earlier
version also carried "violated at some point last year", "longest run" and
"quarters since last violation". They restate the two yearly counts, and with
all of them in the model the fitted signs stopped making sense: a system was
told that *not* violating last year raised its risk. A score that has to be
explained cannot afford that, and dropping them cost nothing measurable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KNOWN, FOLLOWING = 8, 4
VIOLATION = set("VS")

FEATURES = [
    "violations_recent_year",     # quarters in violation, most recent 4 known quarters
    "violations_earlier_year",    # quarters in violation, the 4 before that
    "in_violation_last_quarter",
    "quarters_significant",       # quarters in significant noncompliance, all 8
    "quarters_undetermined",
    "log10_population",
    "is_community_system",
    "is_transient_system",
    "surface_water",
    "purchased_water",
    "privately_owned",
]

DESCRIPTIONS = {
    "violations_recent_year": "quarters in violation in the most recent year",
    "violations_earlier_year": "quarters in violation in the year before that",
    "in_violation_last_quarter": "in violation in the most recent quarter",
    "quarters_significant": "quarters in significant noncompliance over the two years",
    "quarters_undetermined": "quarters with undetermined status",
    "log10_population": "population served",
    "is_community_system": "community water system",
    "is_transient_system": "transient non-community system",
    "surface_water": "surface water source",
    "purchased_water": "water purchased from another system",
    "privately_owned": "privately owned",
}


def history_features(history: str) -> dict[str, float] | None:
    """Features from the first eight quarters; None if the string is too short."""
    if not isinstance(history, str) or len(history) < KNOWN + FOLLOWING:
        return None
    known = history[:KNOWN]
    flags = [c in VIOLATION for c in known]
    return {
        "violations_recent_year": float(sum(flags[4:])),
        "violations_earlier_year": float(sum(flags[:4])),
        "in_violation_last_quarter": float(flags[-1]),
        "quarters_significant": float(known.count("S")),
        "quarters_undetermined": float(known.count("U")),
    }


def target(history: str) -> float | None:
    """1 if in noncompliance in quarters 9-12, 0 if not, None if it cannot be told."""
    if not isinstance(history, str) or len(history) < KNOWN + FOLLOWING:
        return None
    following = history[KNOWN:KNOWN + FOLLOWING]
    if any(c in VIOLATION for c in following):
        return 1.0
    if following.count("U") == FOLLOWING:
        return None
    return 0.0


def build(systems: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Feature table, target and identifying columns for systems with usable history."""
    rows, labels, keep = [], [], []
    population = pd.to_numeric(systems["population"], errors="coerce").fillna(0).clip(lower=0)
    for i, record in enumerate(systems.itertuples(index=False)):
        feats, label = history_features(record.history), target(record.history)
        if feats is None or label is None:
            continue
        source = record.primary_source or ""
        feats.update({
            "log10_population": float(np.log10(population.iloc[i] + 1.0)),
            "is_community_system": float(record.pws_type == "CWS"),
            "is_transient_system": float(record.pws_type == "TNCWS"),
            "surface_water": float(source.startswith(("SW", "GU"))),
            "purchased_water": float(source.endswith("P")),
            "privately_owned": float(record.owner_type == "P"),
        })
        rows.append(feats)
        labels.append(label)
        keep.append(i)
    X = pd.DataFrame(rows, columns=FEATURES)
    y = pd.Series(labels, name="violation_next_year")
    info = systems.iloc[keep][["pwsid", "pws_name", "state", "population", "history"]]
    return X, y, info.reset_index(drop=True)
