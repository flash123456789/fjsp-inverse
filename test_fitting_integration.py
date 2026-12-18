"""Estimate indirect leakage by surrogate fitting and integration."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import json
import numpy as np
import time
from tqdm import tqdm
import argparse

import utils


def main():
    """Evaluate all instances in a directory with the surrogate estimator."""
    # Parse experiment settings.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source_dir",
        type=str,
        default="instances/V2/6x4",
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
    parser.add_argument(
        "--near_optimal",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--epsilon_factor",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--fit_method",
        choices=["norm", "logistic"],
        default="norm",
    )

    args = parser.parse_args()
    source_dir = args.source_dir
    workers = args.workers
    solve_limit = args.solve_limit
    prior_mode = args.prior_mode
    lb = args.lb
    ub = args.ub
    epsilon_factor = args.epsilon_factor
    fit_method = args.fit_method

    # Number of candidate instances sampled at each value of Z.
    sample_count = 1000

    print(f"************* {source_dir} *************")
    instances = []
    for file in sorted(os.listdir(source_dir)):
        path = os.path.join(source_dir, file)

        with open(path, "r", encoding="utf-8") as f:
            instances.append(json.load(f))

    # Evaluate each published schedule independently.
    for instance_id in range(len(instances)):
        instance_start = time.perf_counter()

        instance = instances[instance_id]
        jobs = instance["jobs"]
        schedule = instance["schedule"]
        value = instance["value"]

        prior_bounds = utils.get_prior_bounds(instance, prior_mode, lb, ub)

        print(f"--------------instance {instance_id+1}---------------")
        # Optionally replace the optimal schedule with an SPT schedule.
        if args.near_optimal:
            public_value, schedule = utils.fjsp_SPT(jobs)
            epsilon = public_value / value - 1

            # Derive the quality threshold from the assumed optimality gap.
            value = round(public_value / (1 + epsilon * epsilon_factor))
            print(f"Near optimal solution, Epsilon: {epsilon:.3f}")

        # Fix the processing times directly revealed by the published schedule.
        scheduled_pt, scheduled_idx = utils.convert_schedule_idx(jobs, schedule)
        box = np.array(prior_bounds, dtype=int)
        print(f"Original: {utils.box_info_entropy(box):.3f}")

        box[scheduled_idx] = np.stack([scheduled_pt, scheduled_pt], axis=1)
        print(f"After direct leakage: {utils.box_info_entropy(box):.3f}")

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

        binary_steps = 0
        # Locate the transition point where the estimated consistency rate reaches 0.5.
        with ProcessPoolExecutor(max_workers=workers) as executor:
            while left < right:
                mid = (left + right) // 2
                binary_steps += 1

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
                    box,
                    jobs,
                    z_value,
                    scheduled_pt,
                    scheduled_idx,
                    dp_table,
                    sample_count,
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
        if fit_method == "norm":
            delta, delta_var, scale, scale_var = utils.fit_cdf(x, y, z_star)
        elif fit_method == "logistic":
            delta, delta_var, scale, scale_var = utils.fit_logistic(x, y, z_star)
        print(f"Fitted delta: {delta:.2f} ± {np.sqrt(delta_var):.2f}")
        print(f"Fitted scale: {scale:.2f} ± {np.sqrt(scale_var):.2f}")

        # Estimate the fraction of consistent candidates by integrating the fitted curve.
        ratio = utils.integration_ratio(
            mu_d,
            sigma_d,
            delta,
            scale,
            z_star,
            lb_d,
            ub_d,
            fit_method,
        )

        print(
            f"After indirect leakage: {(utils.box_info_entropy(box)+np.log2(ratio)):.3f}, Ratio: 10^{np.log10(ratio):.2f}"
        )

        print(f"Total time: {time.perf_counter() - instance_start:.2f} s")
        print(f"Total checks: {(binary_steps + len(x)) * sample_count}")


if __name__ == "__main__":
    main()
