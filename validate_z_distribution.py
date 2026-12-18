"""Validate the normal approximation of the distribution of Z."""

import os
import json
import numpy as np
from scipy.stats import norm
import argparse
from pathlib import Path
import csv

import utils


def main():
    """Compare the exact and approximated distributions for one instance."""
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
    prior_mode = args.prior_mode
    lb = args.lb
    ub = args.ub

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

    # Compute the mean and standard deviation of Z.
    mu_d = np.sum((unfixed_lbs + unfixed_ubs) / 2)
    sigma_d = np.sqrt(np.sum(((unfixed_ubs - unfixed_lbs + 1) ** 2 - 1) / 12))

    # Compute the exact PMF by convolution and evaluate the normal PDF.
    z, exact_pmf = utils.compute_exact_z_distribution(
        unfixed_dims, unfixed_lbs, unfixed_ubs
    )
    estimated_pdf = norm.pdf(z, loc=mu_d, scale=sigma_d)

    # Save both distributions for comparison.
    version, dataset = Path(source_dir).parts[-2:]
    output_file = f"z_distribution_{version}_{dataset}_instance_{instance_id + 1}.csv"

    with open(output_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["z", "exact_pmf", "estimated_pdf"])

        for z_value, exact_probability, estimated_density in zip(
            z, exact_pmf, estimated_pdf
        ):
            writer.writerow([z_value, exact_probability, estimated_density])

    print(f"MSE: {np.mean((exact_pmf-estimated_pdf)**2):.4g}")


if __name__ == "__main__":
    main()
