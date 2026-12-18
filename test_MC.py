"""Estimate indirect leakage using uniform Monte Carlo sampling."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import os
import json
import numpy as np
import time
from tqdm import tqdm
import argparse

import utils


def main():
    """Evaluate all instances in a directory with the Monte Carlo baseline."""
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
        "--sample_count",
        type=int,
        default=100000,
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=1000,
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

    args = parser.parse_args()
    source_dir = args.source_dir
    workers = args.workers
    count = args.sample_count
    batch = args.batch
    solve_limit = args.solve_limit
    prior_mode = args.prior_mode
    lb = args.lb
    ub = args.ub
    epsilon_factor = args.epsilon_factor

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

        # Sample uniformly from the candidate space after direct leakage.
        statuses = []
        with ProcessPoolExecutor(
            max_workers=workers, max_tasks_per_child=batch
        ) as executor:
            with tqdm(total=count) as pbar:
                for start in range(0, count, batch):
                    samples = utils.sample_box(box, count=min(batch, count - start))
                    candidate_instances = utils.convert_samples(jobs, samples)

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

                    for f in as_completed(futures):
                        statuses.append(f.result())
                        pbar.update(1)

        if statuses.count("unknown") / len(statuses) > 0.01:
            raise Exception(
                "The number of unknowns is too large. The solve time is insufficient."
            )
        elif statuses.count("valid") == 0:
            raise Exception(
                "Valid parameters not found. The number of samples is insufficient."
            )

        # Exclude unresolved instances from the consistency-rate estimate.
        rate = statuses.count("valid") / (
            statuses.count("valid") + statuses.count("invalid")
        )

        print(
            f"After indirect leakage: {(utils.box_info_entropy(box)+np.log2(rate)):.3f}, Rate: {rate:.3g}"
        )

        print(f"Total time: {time.perf_counter() - instance_start:.2f} s")


if __name__ == "__main__":
    main()
