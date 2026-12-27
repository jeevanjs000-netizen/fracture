# Fracture

A probabilistic decision engine for operational failures,
resource-constrained intervention, and the value of information.

## Overview

Identifying the most probable cause of an operational failure
does not necessarily determine the best response.

Fracture models interconnected transaction infrastructure,
infers hidden failure states from imperfect observations,
and selects interventions that minimize expected operational loss.

The engine can also determine whether obtaining additional
information is more valuable than intervening immediately.

## Architecture

```text
Failure propagation
        |
Noisy monitoring observations
        |
Exact Bayesian inference
        |
Posterior failure-state distribution
        |
Intervention optimization
        |
Value-of-information analysis
        |
Adaptive decision policy
```

## Methodology

- Directed dependency graph with probabilistic failure propagation.
- Exact enumeration of 256 edge configurations.
- Bayesian inference over possible root causes and failure states.
- Expected-loss minimization under budget and time constraints.
- Two-stage decision policies with imperfect diagnostic tests.
- Reproducible Monte Carlo benchmarks.

## Experimental Results

Evaluated on 5,000 synthetic incidents across five scenarios.

| Scenario | Immediate loss | Adaptive loss | Mean loss reduction |
|---|---:|---:|---:|
| Matched assumptions | 1371.97 | 1219.60 | 11.11% |
| Noisy monitoring | 1885.84 | 1684.04 | 10.70% |
| Propagation shift | 943.05 | 883.66 | 6.30% |
| Diagnostic shift | 1471.22 | 1503.93 | -2.22% |
| Combined shift | 1383.09 | 1344.49 | 2.79% |

Under matched assumptions, adaptive optimization reduced
mean loss by 13.75% compared with repairing the most probable
root cause and reduced P95 loss by 13.51% compared with
immediate optimization.

### Statistical Evaluation

| Scenario | Mean savings | Approximate 95% CI |
|---|---:|---:|
| Matched | 152.37 | [107.02, 197.72] |
| Noisy monitoring | 201.80 | [151.60, 252.00] |
| Propagation shift | 59.39 | [25.29, 93.49] |
| Diagnostic shift | -32.71 | [-91.79, 26.36] |
| Combined shift | 38.60 | [-4.38, 81.57] |

Confidence intervals are based on paired differences in
simulated incident losses. Three scenarios support a positive
improvement; the remaining two are inconclusive.

## Key Findings

1. The most probable root cause is not necessarily the
   economically optimal intervention.

2. Additional information is valuable only when its expected
   decision benefit exceeds its acquisition cost and delay.

3. Under noisy monitoring, root-cause accuracy dropped from
   68.7% to 35.5%, yet adaptive optimization still reduced
   mean loss by 10.70% relative to immediate optimization.

4. Overestimating diagnostic accuracy can make investigation
   counterproductive. Accurate uncertainty estimates matter
   as much as sophisticated decision policies.

## Limitations

- All incidents, probabilities and costs are synthetic.
- Each incident has exactly one initial root cause.
- Initial root-cause probabilities are uniform.
- Edge propagation and monitoring errors are independent.
- Recovery dynamics are simplified.
- Policies evaluate one diagnostic followed by one intervention.
- Exact edge enumeration scales exponentially with graph size.
- Results do not establish real-world financial performance.

## Getting Started

Requires Python 3.11.

```bash
pip install -r requirements.txt
```

Launch the interactive dashboard:

```bash
python -m streamlit run app.py
```

Reproduce the benchmarks:

```bash
python -m experiments.benchmark
```

Run automated tests:

```bash
python -m pytest -q
```

## Project Structure

```text
fracture/
├── app.py
├── src/
│   ├── simulator.py
│   ├── inference.py
│   ├── intervention.py
│   └── information.py
├── experiments/
│   └── benchmark.py
├── results/
│   ├── benchmark.csv
│   └── benchmark_summary.csv
├── tests/
├── decision_memo.md
├── requirements.txt
└── README.md
```

See [Decision Memo](decision_memo.md) for the operational
implications of the experimental findings.