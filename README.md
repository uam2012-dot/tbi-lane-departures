# Distraction-Induced Lane Departures in Drivers with Traumatic Brain Injury

Analysis code for:

> Morkutė, U. A., Boyle, L. N., Neyens, D. M., & Schultheis, M. T. *Distraction-Induced Lane Departures in Drivers with Traumatic Brain Injury: Cognitive Predictors and Implications for Adaptive Driver Assistance Systems.*

`tbi_lane_departure_analysis.py` reproduces every statistic, table (1–4) and figure (1–4) in the paper from the archived on-road dataset (`TBItasks6.csv`; Neyens, Boyle & Schultheis, 2015; NIH R01-HD050718).

## Data

The dataset is **not** included here. It was provided by the original investigators for secondary analysis and is governed by the original grant's data sharing agreement. Please direct requests for data access to the corresponding author.

## Running

```bash
pip install -r requirements.txt
python tbi_lane_departure_analysis.py path/to/TBItasks6.csv
```

The script prints all results to the console (see `results_output.txt` for a reference run) and writes the figures to `figures/` as EPS and PNG.

In Google Colab:

```python
!wget -q https://raw.githubusercontent.com/uam2012-dot/tbi-lane-departures/main/tbi_lane_departure_analysis.py
from google.colab import files; files.upload()   # choose TBItasks6.csv
!python tbi_lane_departure_analysis.py TBItasks6.csv
```

## What the script does

| Section | Paper |
|---|---|
| 0. Sample, exclusions (TBI005, TBI024), demographics, distribution of lane departures | §2.2, §2.6 |
| 1. Group descriptives, Cohen's *d* with bootstrap 95% CI (B = 10,000, seed 42), Mann–Whitney *U* | Table 1 |
| 2. Rate-normalised departures per minute and segment durations | Table 2 |
| 3. Wilcoxon signed-rank (task vs matched baseline), Holm–Bonferroni across 6 tests | Table 3 |
| 4. Spearman (pooled, per task, within group), partial Spearman, negative-binomial GEE | §3.3 |
| 5. CognitiveScore quartiles | Table 4, Figure 3 |
| 6. Gaze and speed correlations | §3.4, Figure 4 |

Analytic sample: N = 35 (16 TBI, 19 HC). TBI005 has no lane departure data in any segment; TBI024 has data for the Radio task only.
