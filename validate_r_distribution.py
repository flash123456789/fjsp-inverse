"""Validate normal CDF and logistic approximations of the consistency-rate function."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import os

import json
import numpy as np
from scipy.special import expit, ndtr
from tqdm import tqdm
import argparse
import csv
from pathlib import Path

import utils


def main():
    """Compare empirical and fitted consistency rates for one instance."""
    # Parse experiment settings.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source_dir",
        type=str,
        default="instances/V2/6x4",
    )
    parser.add_argument(
        "--instance_id",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=6,
    )
    parser.add_argument(
        "--solve_limit",
        type=float,
        default=60,
    )
    parser.add_argument(
        "--prior_mode",
        type=str,
        choices=["provided", "uniform", "minmax"],
        default="provided",
    )
    parser.add_argument(
        "--lb",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--ub",
        type=int,
        default=99,
    )

    args = parser.parse_args()
    source_dir = args.source_dir
    workers = args.workers
    solve_limit = args.solve_limit
    prior_mode = args.prior_mode
    lb = args.lb
    ub = args.ub

    # Number of candidate instances sampled at each value of Z.
    sample_count = 1000

    instances = []
    for file in sorted(os.listdir(source_dir)):
        path = os.path.join(source_dir, file)

        with open(path, "r", encoding="utf-8") as f:
            instances.append(json.load(f))

    instance_id = args.instance_id
    instance = instances[instance_id]
    jobs = instance["jobs"]
    schedule = instance["schedule"]
    value = instance["value"]

    prior_bounds = utils.get_prior_bounds(instance, prior_mode, lb, ub)

    print(f"--------------instance {instance_id + 1}---------------")

    # Fix the processing times directly revealed by the published schedule.
    scheduled_pt, scheduled_idx = utils.convert_schedule_idx(jobs, schedule)
    box = np.array(prior_bounds, dtype=int)
    box[scheduled_idx] = np.stack([scheduled_pt, scheduled_pt], axis=1)

    # Identify the unrevealed processing times whose sum defines Z.
    unfixed_dims = len(box) - len(scheduled_idx)
    assert unfixed_dims > 0
    unfixed_mask = np.ones(len(box), dtype=bool)
    unfixed_mask[scheduled_idx] = False

    unfixed_lbs = box[unfixed_mask, 0]
    unfixed_ubs = box[unfixed_mask, 1]

    # Precompute the DP table for uniform sampling conditional on Z.
    dp_table = utils.build_dp(unfixed_dims, unfixed_ubs - unfixed_lbs)

    # Compute the mean, standard deviation, and support of Z.
    mu_d = np.sum((unfixed_lbs + unfixed_ubs) / 2)
    sigma_d = np.sqrt(np.sum(((unfixed_ubs - unfixed_lbs + 1) ** 2 - 1) / 12))
    lb_d = int(np.sum(unfixed_lbs))
    ub_d = int(np.sum(unfixed_ubs))

    left = lb_d
    right = ub_d

    # Locate the transition point where the estimated consistency rate reaches 0.5.
    with ProcessPoolExecutor(max_workers=workers) as executor:
        while left < right:
            mid = (left + right) // 2

            candidate_instances = utils.sample_instances(
                box, jobs, mid, scheduled_pt, scheduled_idx, dp_table, sample_count
            )

            futures = [
                executor.submit(
                    utils.valid_instances,
                    candidate_instance,
                    schedule,
                    value,
                    solve_limit,
                )
                for candidate_instance in candidate_instances
            ]
            statuses = [
                f.result() for f in tqdm(as_completed(futures), total=len(futures))
            ]

            if statuses.count("unknown") / len(statuses) > 0.01:
                raise Exception(
                    "The number of unknowns is too large. The solve time is insufficient."
                )

            # Exclude unresolved instances from the consistency-rate estimate.
            rate = statuses.count("valid") / (
                statuses.count("valid") + statuses.count("invalid")
            )

            if rate >= 0.5:
                right = mid
            else:
                left = mid + 1

    z_star = left
    print(f"Estimated z*: {z_star}")

    # Estimate r(z) at representative values of Z.
    x = utils.sample_Z(int(mu_d), z_star, lb_d, ub_d)
    y = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for z_value in x:
            candidate_instances = utils.sample_instances(
                box, jobs, z_value, scheduled_pt, scheduled_idx, dp_table, sample_count
            )

            futures = [
                executor.submit(
                    utils.valid_instances,
                    candidate_instance,
                    schedule,
                    value,
                    solve_limit,
                )
                for candidate_instance in candidate_instances
            ]
            statuses = [
                f.result() for f in tqdm(as_completed(futures), total=len(futures))
            ]

            if statuses.count("unknown") / len(statuses) > 0.01:
                raise Exception(
                    "The number of unknowns is too large. The solve time is insufficient."
                )

            rate = statuses.count("valid") / (
                statuses.count("valid") + statuses.count("invalid")
            )

            y.append(rate)

    print(f"List Z: {x}")
    print(f"List rate: {[round(rate, 3) for rate in y]}")

    # Fit the consistency curve.
    norm_delta, norm_delta_var, norm_scale, norm_scale_var = utils.fit_cdf(x, y, z_star)
    print(f"Fitted normal CDF delta: {norm_delta:.2f} ± {np.sqrt(norm_delta_var):.2f}")
    print(f"Fitted normal CDF scale: {norm_scale:.2f} ± {np.sqrt(norm_scale_var):.2f}")

    logistic_delta, logistic_delta_var, logistic_scale, logistic_scale_var = (
        utils.fit_logistic(x, y, z_star)
    )
    print(
        f"Fitted logistic delta: {logistic_delta:.2f} ± {np.sqrt(logistic_delta_var):.2f}"
    )
    print(
        f"Fitted logistic scale: {logistic_scale:.2f} ± {np.sqrt(logistic_scale_var):.2f}"
    )

    # Independently estimate r(z) over the entire support of Z.
    z = np.arange(lb_d, ub_d + 1)
    r = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for z_value in z:
            candidate_instances = utils.sample_instances(
                box, jobs, z_value, scheduled_pt, scheduled_idx, dp_table, sample_count
            )

            futures = [
                executor.submit(
                    utils.valid_instances,
                    candidate_instance,
                    schedule,
                    value,
                    solve_limit,
                )
                for candidate_instance in candidate_instances
            ]
            statuses = [
                f.result() for f in tqdm(as_completed(futures), total=len(futures))
            ]

            if statuses.count("unknown") / len(statuses) > 0.01:
                raise Exception(
                    "The number of unknowns is too large. The solve time is insufficient."
                )

            rate = statuses.count("valid") / (
                statuses.count("valid") + statuses.count("invalid")
            )

            r.append(rate)

    empirical_r = np.array(r)
    norm_r = ndtr((z - (z_star + norm_delta)) / norm_scale)
    logistic_r = expit((z - (z_star + logistic_delta)) / logistic_scale)

    # Save empirical and fitted consistency rates for comparison.
    version, dataset = Path(source_dir).parts[-2:]
    output_file = f"r_distribution_{version}_{dataset}_instance_{instance_id + 1}.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["z", "empirical_r", "norm_r", "logistic_r"])

        for row in zip(z, empirical_r, norm_r, logistic_r):
            writer.writerow(row)

    print(f"Normal CDF MSE: {np.mean((empirical_r-norm_r)**2):.4g}")
    print(f"Logistic MSE: {np.mean((empirical_r-logistic_r)**2):.4g}")


if __name__ == "__main__":
    main()
