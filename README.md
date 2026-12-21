# Water system compliance risk

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)

An auditable risk score for Safe Drinking Water Act noncompliance at public
water systems. For every system it gives the estimated chance of
noncompliance in the coming year and the reasons for that number, written out
so that a regulator can check them by hand and the system can contest them.

The model is deliberately a plain one. A prediction that directs inspections
or enforcement has to be explained to the people it affects, and "the
algorithm said so" is not an explanation. So the question this project asks
is practical: **how much accuracy does a fully transparent model give up, and
what can no model tell you from compliance records alone?**

## Data

EPA's Enforcement and Compliance History Online (ECHO) publishes, for every
public water system, a twelve-quarter compliance history: one character per
quarter marking no violation, noncompliance, significant noncompliance, or
undetermined.

- **25,955 active systems** in eight states (Arkansas, Louisiana,
  Mississippi, New Mexico, North Carolina, Oklahoma, Pennsylvania, Texas),
  downloaded December 2026.
- **Quarters 1 to 8** are what the model may see. **Quarters 9 to 12** are
  the outcome: was the system in noncompliance at any point in that year?
- 43 percent were. "Noncompliance" here includes monitoring and reporting
  violations as well as health-based ones; ECHO's quarterly history does not
  separate them.

No field that summarizes the whole three years (the count of quarters in
violation, the current-violation flag, the serious-violator flag) is used as
an input, because each would leak the answer.

## The model

Eleven inputs, all on file with the regulator already: violations in the most
recent year, violations in the year before, whether the system was in
violation last quarter, quarters of significant noncompliance, undetermined
quarters, population, system type, source water, purchased water, ownership.

A logistic regression combines them. Its output is a sum of one term per
input, so the explanation of any score is exact:

```text
System A: 99% estimated chance of noncompliance in the coming year (average system: 47%).
  raises risk  +1.61  in violation in the most recent quarter: yes
  raises risk  +1.10  quarters in significant noncompliance over the two years: 8
  raises risk  +0.93  quarters in violation in the most recent year: 4
  raises risk  +0.65  quarters in violation in the year before that: 4

System B: 22% estimated chance of noncompliance in the coming year (average system: 47%).
  lowers risk  -0.80  in violation in the most recent quarter: no
  lowers risk  -0.50  quarters in violation in the most recent year: 0
  raises risk  +0.39  surface water source: yes
  lowers risk  -0.30  quarters in violation in the year before that: 0
```

The numbers are log-odds. They add up, with the model's intercept, to exactly
the score shown; the test suite checks this to nine decimal places. The whole
model fits on one chart (right-hand panel below).

## Results

Every state was held out in turn and scored by a model trained on the other
seven.

![Evaluation](docs/figures/evaluation.png)

| | AUC | Average precision | Violators found in top 10% | top 20% | top 30% |
|---|---|---|---|---|---|
| Transparent model | 0.864 | 0.875 | 22.5% | 44.8% | 65.0% |
| Gradient boosting (benchmark) | 0.869 | 0.874 | 22.4% | 44.9% | 65.0% |
| Rule: rank by quarters in violation | 0.857 | 0.834 | 22.6% | 44.9% | 59.9% |
| Rule: violated in the last year | 0.800 | 0.688 | 17.2% | 34.5% | 51.7% |

Held-out AUC by state ranges from 0.81 (Mississippi) to 0.93 (Louisiana, New
Mexico, Oklahoma) for the transparent model.

**1. Transparency costs almost nothing here.** The black-box benchmark leads
by 0.005 AUC and trails slightly on average precision. Whatever
non-linearity gradient boosting found is not worth an unexplainable score.

**2. For the worst offenders, counting is enough.** A regulator who simply
ranks systems by quarters in violation finds the same share of next year's
violators in the top tenth and top fifth as either model. The systems at the
top of every list are the chronic ones, and nobody needs machine learning to
find them.

**3. The model earns its place in the middle of the list.** Reviewing 30
percent of systems, it finds 65 percent of next year's violators against 60
percent for the counting rule, because it weighs recency and system type
where the rule only counts. It also gives calibrated probabilities (centre
panel; Brier score 0.128), which a count cannot.

**4. Nothing here predicts a first violation.** 11,808 systems had a clean
record for two years. 1,644 of them (14 percent) were in noncompliance the
next year, and they are 15 percent of all violators. On those systems the
model does no better than chance (AUC 0.49). Refitting both models on
clean-record systems alone, to give them every advantage, reaches 0.54 for
the transparent model and 0.50 for gradient boosting.

The fourth result is the one that matters most. Size, source water, system
type and ownership say almost nothing about which well-behaved system will
fail next. Compliance records describe failures after they are recorded.
Anticipating a new one needs information about the condition and operation
of the system itself: sensor data, asset condition, operator capacity.
Filing records cannot stand in for observing the infrastructure.

## A note on how the model was built

An earlier version carried three more history features ("violated at some
point last year", "longest run of violations", "quarters since last
violation"). They overlap with the yearly counts, and with all of them in the
model some fitted signs came out backwards: a system was told that *not*
violating last year raised its risk. The arithmetic was correct and the
explanation was indefensible. Removing the overlapping features cost 0.002
AUC and made every coefficient point the way a regulator would expect. For a
model whose purpose is to be explained, that trade is not close.

## Limitations

- **One outcome year.** Each system contributes a single
  two-years-then-one-year window, all ending at the same date. The model has
  not been tested across different years.
- **Eight states.** Leave-one-state-out results suggest the model transfers
  between these states. Other states record and report violations
  differently.
- **Violations are what was recorded.** A state that inspects more finds
  more. The base rate runs from 25 percent (North Carolina) and 26 percent (Mississippi) to
  71 percent (Oklahoma), which reflects reporting practice as much as water
  quality.
- **Not severity-weighted.** A late monitoring report and an exceedance of a
  health-based limit count the same.
- **A risk score is a reason to look, not a finding.** It should direct
  technical assistance and inspection, and should never by itself be the
  basis for an enforcement action.

## Use

```bash
pip install -e ".[dev]"
pytest                                   # 12 tests, offline
python experiments/run_all.py            # downloads ECHO records, reproduces everything above

pwsrisk evaluate --states TX LA OK AR
pwsrisk explain TX1230001 --states TX LA OK AR
pwsrisk rank --states TX --top 20
```

## Data source

U.S. Environmental Protection Agency, Enforcement and Compliance History
Online, Safe Drinking Water Act web services.
<https://echo.epa.gov/tools/web-services>

ECHO data are public. This project is not affiliated with or endorsed by EPA.

## More

- [Methods note](docs/METHODS.md)
- [Runnable example](examples/quickstart.py)
- [Changelog](CHANGELOG.md)

## License

MIT. See [LICENSE](LICENSE).
