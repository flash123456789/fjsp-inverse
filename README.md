# Privacy Leakage from Published FJSP Schedules

This repository is the official implementation of the paper **"Quantifying Privacy Leakage from Published Flexible Job-Shop Schedules"**, accepted to AAAI 2027.

We quantify privacy leakage in FJSP schedule publication as the entropy reduction over the candidate space of processing-time matrices and decompose it into two components:

- **Direct leakage** arises from published machine assignments and operation timings.
- **Indirect leakage** arises from the assumed optimality or near-optimality of the published schedule.

An extended version of the paper is available on Zenodo: https://zenodo.org/records/25174379

The extended version provides additional theoretical analysis, experimental results, and detailed proofs. It adopts a more representative dataset (`instances/V2`) and normal CDF fitting for improved accuracy and closed-form integration. These are the default settings in this repository. The original dataset (`instances/V1`) and logistic fitting are retained for reproducibility.

## Quick Start

Run the following commands from the repository root using Python 3.12.

```bash
pip install -r requirements_py312.txt
```

Run the proposed surrogate estimator on the ten `4x3` instances:

```bash
python test_fitting_integration.py --source_dir instances/V2/4x3
```

For comparison, run the uniform Monte Carlo (MC) baseline with $10^5$ samples per instance:

```bash
python test_MC.py --source_dir instances/V2/4x3 --sample_count 100000
```

Both methods report entropy values in bits, with leakage measured by the corresponding entropy reduction.

## Reproduction Guide

All figure and table numbers refer to the extended version of the paper. Appendix E presents the results from the original conference version.

### Figure 4 and Table 2: Estimation Accuracy and Cost

Compare the surrogate estimator with uniform MC on the `6x4` instances.

```bash
python test_fitting_integration.py --source_dir instances/V2/6x4
python test_MC.py --source_dir instances/V2/6x4 --sample_count 100000
```

### Figure 5: Errors in the Assumed Optimality Gap

Evaluate the effect of optimality-gap estimation errors on indirect leakage (`{factor}` = `0.9` / `1.0` / `1.1`).

```bash
python test_fitting_integration.py --source_dir instances/V2/6x4 --near_optimal --epsilon_factor {factor}
```

### Figure 6: Privacy Leakage across Problem Scales

Evaluate privacy leakage across four problem scales (`{scale}` = `4x3` / `6x4` / `8x5` / `10x6`).

```bash
python test_fitting_integration.py --source_dir instances/V2/{scale}
```

### Figure 7: Privacy Leakage on Behnke Instances

Evaluate privacy leakage on the five Behnke benchmark instances.

```bash
python test_fitting_integration.py --source_dir instances/V2/Behnke
```

### Figure D.1: Approximation Accuracy

Validate the approximations of $Z$ and $r(z)$ on the first instance of each problem scale (`{scale}` = `4x3` / `6x4` / `8x5` / `10x6`).

```bash
python validate_z_distribution.py --source_dir instances/V2/{scale} --instance_id 0
python validate_r_distribution.py --source_dir instances/V2/{scale} --instance_id 0
```

### Table D.1: Discrete Weighted Summation vs. Closed-Form Integration

Compare the two integration methods on the Figure 6 instances using the same normal CDF fit. In `utils.py`, reuse the summation logic of the logistic branch in `integration_ratio()` with `log_cdf = norm.logcdf(t)`.

### Figure E.1 and Table E.2: Estimation Accuracy and Cost

Compare logistic fitting with uniform MC on the `V1/6x4` instances.

```bash
python test_fitting_integration.py --source_dir instances/V1/6x4 --prior_mode uniform --fit_method logistic
python test_MC.py --source_dir instances/V1/6x4 --prior_mode uniform --sample_count 100000
```

### Figure E.2: Privacy Leakage across Problem Scales

Estimate privacy leakage at four problem scales using logistic fitting (`{scale}` = `4x3` / `6x4` / `8x5` / `10x6`).

```bash
python test_fitting_integration.py --source_dir instances/V1/{scale} --prior_mode uniform --fit_method logistic
```

### Figure E.3: Optimal and SPT Schedules

Compare privacy leakage under optimal and SPT schedules on the `V1/6x4` instances.

```bash
python test_fitting_integration.py --source_dir instances/V1/6x4 --prior_mode uniform --fit_method logistic
python test_fitting_integration.py --source_dir instances/V1/6x4 --prior_mode uniform --fit_method logistic --near_optimal
```

### Figure E.4: Privacy Leakage on Brandimarte Instances

Evaluate privacy leakage on the five Brandimarte benchmark instances.

```bash
python test_fitting_integration.py --source_dir instances/V1/Brandimarte --prior_mode minmax --fit_method logistic
```

## Files

- `instances/V2/`: Default dataset for the extended version, including synthetic (`4x3`, `6x4`, `8x5`, `10x6`) and Behnke instances.
- `instances/V1/`: Legacy dataset of synthetic and Brandimarte instances retained for reproducibility.
- `test_fitting_integration.py`: Surrogate estimator with normal CDF or logistic fitting.
- `test_MC.py`: Uniform Monte Carlo baseline.
- `validate_z_distribution.py` and `validate_r_distribution.py`: Approximation checks for $Z$ and $r(z)$.
- `utils.py`: Utility functions.
