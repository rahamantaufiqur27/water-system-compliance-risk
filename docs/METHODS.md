# Methods

This note describes what the code in `src/pwsrisk` computes, step by step.
The README reports the results. File and function names are given so that
every statement can be checked against the source.

## 1. Records (`data.py`)

`fetch_state` requests nine columns per public water system from the ECHO
Safe Drinking Water Act service. `parse` renames them (mapping in `COLUMNS`):
`pws_name`, `pwsid`, `state`, `pws_type`, `primary_source`, `population`,
`activity`, `owner_type`, `history`. All values are kept as text.

`history` is ECHO's `SDWA3yrComplQtrsHistory`: one character per quarter,
oldest first. `_` is no violation identified, `V` noncompliance, `S`
significant noncompliance, `U` undetermined. The first twelve characters are
official quarters. A thirteenth, when present, is ignored.

`load` reads one cached file per state (`echo_sdwa_<STATE>.csv` in the cache
folder) or downloads it, keeps rows with `activity == "A"`, and drops repeated
`pwsid` values. `_get` tries a request up to 8 times with a 300-second
timeout, sleeping `6 * (attempt + 1)` seconds after each failure. ECHO reports
throttling as a JSON `Error` object with HTTP 200, so a response whose first
300 characters contain `"Error"` counts as a failure.

## 2. Window split and target (`features.py`)

Constants: `KNOWN = 8`, `FOLLOWING = 4`, `VIOLATION = {"V", "S"}`. Let
`h_1 ... h_12` be the first twelve characters of `history`. Quarters 1 to 8
are the known window and produce features. Quarters 9 to 12 are the following
year and produce the target. `target` returns

- `1` if any of `h_9 ... h_12` is `V` or `S`;
- no label if all four of `h_9 ... h_12` are `U`;
- `0` otherwise.

`build` drops a system when `history` is shorter than 12 characters or has no
label.

## 3. Features (`features.py`)

`FEATURES` lists eleven inputs. With `v_q = 1` when `h_q` is `V` or `S`, and
`0` otherwise:

| Feature | Definition | Function |
|---|---|---|
| `violations_recent_year` | `v_5 + v_6 + v_7 + v_8` | `history_features` |
| `violations_earlier_year` | `v_1 + v_2 + v_3 + v_4` | `history_features` |
| `in_violation_last_quarter` | `v_8` | `history_features` |
| `quarters_significant` | count of `S` in `h_1 ... h_8` | `history_features` |
| `quarters_undetermined` | count of `U` in `h_1 ... h_8` | `history_features` |
| `log10_population` | `log10(P + 1)` | `build` |
| `is_community_system` | `pws_type == "CWS"` | `build` |
| `is_transient_system` | `pws_type == "TNCWS"` | `build` |
| `surface_water` | `primary_source` starts with `SW` or `GU` | `build` |
| `purchased_water` | `primary_source` ends with `P` | `build` |
| `privately_owned` | `owner_type == "P"` | `build` |

`P` is `population` as a number, with non-numeric values set to 0 and negative
values clipped to 0. Indicators are coded 1 and 0. No feature reads quarters 9
to 13 or any ECHO field that summarizes all three years.

## 4. Models (`model.py`)

`make_transparent` returns a pipeline of `StandardScaler` and
`LogisticRegression(C=1.0, max_iter=2000)`. Other settings are the library
defaults. For feature `j` with raw value `x_j`, training mean `m_j`, training
standard deviation `s_j`, fitted coefficient `w_j`, and intercept `b`:

    z_j      = (x_j - m_j) / s_j
    log-odds = b + sum_j w_j * z_j
    p        = 1 / (1 + exp(-log-odds))

`p` is the estimated probability of noncompliance in the following year.

`make_benchmark` returns `HistGradientBoostingClassifier(max_depth=4,
learning_rate=0.06, max_iter=300, random_state=seed)` with `seed = 0` by
default. It is fitted only for comparison.

## 5. Explanations (`model.py`)

`explain` returns one term per feature, `c_j = w_j * z_j`, in log-odds,
ordered by absolute size. `b + sum_j c_j` equals the log-odds of the reported
probability; the test suite checks this to an absolute tolerance of `1e-9`.
The "average system" probability is `1 / (1 + exp(-b))`: the score of a
system whose features all equal the training means. It is not the observed
share of systems in noncompliance.

`Explanation.text` prints terms with `|c_j| > 0.02`, at most `top` of them
(default 4; the command line `explain` uses 6). Population is printed as
`10 ** x - 1`. `coefficients` tabulates `w_j`, `exp(w_j)` and `s_j` for every
feature, which is the whole model.

## 6. Evaluation (`model.py`, `experiments/run_all.py`)

`evaluate_by_state` holds out each state in turn, fits both models on the
other states, and scores the held-out state. It raises `ValueError` with
fewer than two states. Held-out scores from all folds are pooled before the
overall metrics are computed. Two rules are scored on the same records:

- `rule_violation_last_year`: 1 if `violations_recent_year > 0`, else 0;
- `rule_quarters_in_violation`: the sum of the two yearly violation counts.

`metrics` reports AUC, average precision, and `capture_at` for fractions 0.10
and 0.20. The Brier score is added for the two models only. Per-state AUC is
skipped for a state where every system has the same outcome. `calibration`
sorts systems by predicted probability, splits them into 10 groups of equal
count, and reports the mean predicted and mean observed outcome of each.

`capture_at(y, score, f)` takes the `n = max(1, round(f * N))` highest-scoring
of `N` systems and returns the number of violators among them divided by
`max(total violators, 1)`. Ties are broken by a random key drawn from
`numpy.random.default_rng(0)`, so that coarse scores are not flattered by row
order and the result is reproducible.

`experiments/run_all.py` adds a capture curve at 50 fractions from 0.02 to
1.0, worked explanations for the highest, median and lowest fitted
probability, and the clean-record analysis. Clean means both yearly violation
counts are 0. Those systems are scored with the full model's held-out scores
and again with `evaluate_by_state` rerun on clean systems only.

## 7. Assumptions

- Any character other than `V` or `S`, including `U`, counts as no violation
  in the features and in the target, unless all four following quarters are
  `U`. `S` quarters are counted again in `quarters_significant`.
- System types other than `CWS` and `TNCWS`, and owner types other than `P`,
  form the reference category. A missing code is indistinguishable from it.

## 8. Known failure modes

- Missing or non-numeric population becomes `log10(0 + 1) = 0`, the same
  value as a system serving nobody.
- `load` never refreshes a cached file. Delete it to download again.
- `explain` labels terms by position in `FEATURES`, so the table passed to it
  must have its columns in that order.
- The command line `explain` and `rank` fit and score the same records, so
  their output is in-sample. `explain` prints a note saying so.
- The two rules take few distinct values. Their `capture_at` results depend
  on the tie-breaking draw, which is fixed but arbitrary.
- The README lists the limits of the data: one outcome window per system,
  eight states, recorded violations only, no severity weighting.
