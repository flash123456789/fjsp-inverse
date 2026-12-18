"""Core solving, sampling, and leakage-estimation utilities for FJSP."""

# jobs[job_id][task_id][alt_id] = (machine_id, processing_time)
# schedule: list of (job_id, task_id, start, alt_id, machine_id, duration)

from ortools.sat.python import cp_model
import collections
import numpy as np
import math
import random
from scipy.stats import norm
from scipy.optimize import curve_fit
from scipy.special import expit


def fjsp_SPT(jobs: list):
    """Construct a schedule using the shortest-processing-time heuristic."""
    num_jobs = len(jobs)
    num_tasks = sum(len(job) for job in jobs)
    num_machines = max(alt[0] for job in jobs for task in job for alt in task) + 1

    # Build the processing-time matrix, with zero indicating ineligible machines.
    job_length = np.zeros([num_jobs], dtype=int)
    op_pt = np.zeros([num_tasks, num_machines])

    col_id = 0
    for job_id in range(len(jobs)):
        job = jobs[job_id]
        for task_id in range(len(job)):
            task = job[task_id]
            for alt in task:
                machine_id = alt[0]
                duration = alt[1]
                op_pt[col_id, machine_id] = duration
            col_id += 1

        job_length[job_id] = len(job)

    job_start_index = np.cumsum(job_length) - job_length
    job_ready = np.zeros([num_jobs])
    machine_ready = np.zeros([num_machines])
    next_task = np.zeros([num_jobs], dtype=int)

    value = 0
    schedule = []

    current_time = 0
    for _ in range(num_tasks):
        # Identify ready operations and available machines.
        candidate_jobs = np.where(
            (job_ready <= current_time) & (next_task < job_length)
        )[0]
        candidate_machines = np.where(machine_ready <= current_time)[0]

        candidate_ops = job_start_index[candidate_jobs] + next_task[candidate_jobs]
        candidate_pt = op_pt[np.ix_(candidate_ops, candidate_machines)]
        valid_op_idx, valid_machine_idx = np.where(candidate_pt > 0)

        valid_jobs = candidate_jobs[valid_op_idx]
        valid_machines = candidate_machines[valid_machine_idx]
        valid_pt = candidate_pt[valid_op_idx, valid_machine_idx]

        # Select the feasible operation-machine pair with the shortest processing time.
        best_idx = np.argmin(valid_pt)
        choose_job = valid_jobs[best_idx]
        choose_machine = valid_machines[best_idx]
        pt = valid_pt[best_idx]

        task_id = next_task[choose_job]
        alt_id = 0
        for alt in jobs[choose_job][task_id]:
            if alt[0] == choose_machine:
                break
            alt_id += 1
        schedule.append([choose_job, task_id, current_time, alt_id, choose_machine, pt])

        job_ready[choose_job] = current_time + pt
        machine_ready[choose_machine] = current_time + pt
        next_task[choose_job] += 1

        # Determine the earliest start time of the next operation.
        unfinished_jobs = np.where(next_task < job_length)[0]
        if len(unfinished_jobs) > 0:
            unfinished_ops = (
                job_start_index[unfinished_jobs] + next_task[unfinished_jobs]
            )
            unfinished_pt = op_pt[np.ix_(unfinished_ops, np.arange(num_machines))]

            earliest_start = np.maximum(
                job_ready[unfinished_jobs][:, None], machine_ready[None, :]
            )
            earliest_start[unfinished_pt <= 0] = np.inf

            current_time = max(current_time, np.min(earliest_start))
        else:
            value = np.max(job_ready)

    return value, schedule


def convert_schedule_idx(jobs: list, schedule: list):
    """Map scheduled alternatives to indices in the flattened time vector."""
    key_to_idx = {}
    flat_pt = []
    idx = 0
    for job_id, job in enumerate(jobs):
        for task_id, task in enumerate(job):
            for alt_id, alt in enumerate(task):
                flat_pt.append(alt[1])
                key_to_idx[(job_id, task_id, alt_id)] = idx
                idx += 1
    flat_pt = np.array(flat_pt, dtype=int)

    scheduled_idx = []
    for item in schedule:
        job_id, task_id, start, alt_id, machine_id, duration = item
        scheduled_idx.append(key_to_idx[(job_id, task_id, alt_id)])

    scheduled_pt = flat_pt[scheduled_idx]

    return scheduled_pt, scheduled_idx


def get_prior_bounds(instance: dict, prior_mode: str, lb: int, ub: int):
    """Determine processing-time bounds under the specified prior mode."""
    jobs = instance["jobs"]

    if prior_mode == "provided":
        prior_bounds = instance["prior_bounds"]
    elif prior_mode == "uniform":
        prior_bounds = [[lb, ub] for job in jobs for task in job for _ in task]
    elif prior_mode == "minmax":
        lb = min(alt[1] for job in jobs for task in job for alt in task)
        ub = max(alt[1] for job in jobs for task in job for alt in task)
        prior_bounds = [[lb, ub] for job in jobs for task in job for _ in task]
    else:
        raise ValueError("Unknown prior mode.")

    return prior_bounds


def box_info_entropy(box: np.ndarray):
    """Compute the entropy of the candidate space in bits."""
    entropy = 0
    for lb, ub in box:
        entropy += math.log2(ub - lb + 1)

    return entropy


def sample_box(box: np.ndarray, count: int):
    """Draw independent uniform samples from the candidate space."""
    samples = np.random.randint(
        low=box[:, 0], high=box[:, 1] + 1, size=(count, len(box))
    )

    return samples


def convert_samples(jobs: list, samples: np.ndarray):
    """Convert flattened processing-time samples into FJSP instances."""
    candidate_instances = []
    for sample in samples:
        idx = 0
        candidate_jobs = []
        for job in jobs:
            candidate_tasks = []
            for task in job:
                candidate_alts = []
                for alt in task:
                    candidate_alts.append((alt[0], sample[idx].item()))
                    idx += 1

                candidate_tasks.append(candidate_alts)

            candidate_jobs.append(candidate_tasks)

        candidate_instances.append(candidate_jobs)

    return candidate_instances


def build_dp(dim: int, widths: np.ndarray):
    """Count bounded integer vectors by dimension and sum."""
    # dp[k][s] counts assignments of the first k shifted variables summing to s.
    dp = [[1]]
    prefix_widths = np.concatenate(([0], np.cumsum(widths)))
    for k in range(1, dim + 1):
        width = widths[k - 1]
        prefix_width = prefix_widths[k - 1]

        prev = dp[-1]
        curr = []
        window = 0
        # Use a sliding window to sum feasible counts from the previous row.
        for total in range(prefix_width + width + 1):
            if total <= prefix_width:
                window += prev[total]
            if total > width:
                window -= prev[total - width - 1]
            curr.append(window)
        dp.append(curr)
    return dp


def sample_fixed_sum(
    dim: int, total: int, unfixed_lbs: np.ndarray, unfixed_ubs: np.ndarray, dp: list
):
    """Uniformly sample a bounded integer vector with a prescribed sum."""
    sample = np.empty(dim, dtype=int)
    # Shift all lower bounds to zero.
    remain = total - np.sum(unfixed_lbs)
    prefix_widths = np.concatenate(([0], np.cumsum(unfixed_ubs - unfixed_lbs)))

    # Sample in reverse order using the prefix counts in the DP table.
    for i in range(dim - 1, -1, -1):
        width = unfixed_ubs[i] - unfixed_lbs[i]

        low = max(0, remain - prefix_widths[i])
        high = min(width, remain)

        # Weight each value by the number of feasible remaining vectors.
        ticket = random.randrange(dp[i + 1][remain])
        cumulative = 0
        for value in range(low, high + 1):
            cumulative += dp[i][remain - value]

            if ticket < cumulative:
                sample[i] = unfixed_lbs[i] + value
                remain -= value
                break

    return sample


def sample_instances(
    box: np.ndarray,
    jobs: list,
    unfixed_total: int,
    scheduled_pt: np.ndarray,
    scheduled_idx: list,
    dp_table: list,
    count: int,
):
    """Uniformly sample candidate instances conditional on Z."""
    unfixed_dims = len(box) - len(scheduled_idx)
    unfixed_mask = np.ones(len(box), dtype=bool)
    unfixed_mask[scheduled_idx] = False

    unfixed_lbs = box[unfixed_mask, 0]
    unfixed_ubs = box[unfixed_mask, 1]

    if not np.sum(unfixed_lbs) <= unfixed_total <= np.sum(unfixed_ubs):
        raise ValueError("Invalid total!")

    candidate_instances = []
    for _ in range(count):
        part_sample = sample_fixed_sum(
            unfixed_dims, unfixed_total, unfixed_lbs, unfixed_ubs, dp_table
        )

        # Combine the revealed and sampled processing times.
        sample = np.empty(len(box), dtype=int)
        sample[scheduled_idx] = scheduled_pt
        sample[unfixed_mask] = part_sample

        candidate_jobs = []
        idx = 0
        for job in jobs:
            candidate_tasks = []
            for task in job:
                candidate_alts = []
                for alt in task:
                    candidate_alts.append((alt[0], sample[idx].item()))
                    idx += 1

                candidate_tasks.append(candidate_alts)
            candidate_jobs.append(candidate_tasks)
        candidate_instances.append(candidate_jobs)

    return candidate_instances


def valid_instances(jobs: list, schedule: list, value: int, limit: float):
    """Check whether a candidate instance satisfies the quality threshold."""
    num_jobs = len(jobs)
    all_jobs = range(num_jobs)

    # Model the flexible jobshop problem.
    model = cp_model.CpModel()

    num_machines = 0
    for job in jobs:
        for task in job:
            for alternative in task:
                num_machines = max(num_machines, alternative[0] + 1)

    all_machines = range(num_machines)

    # Global storage of variables.
    intervals_per_resources = collections.defaultdict(list)
    starts = {}  # indexed by (job_id, task_id).
    presences = {}  # indexed by (job_id, task_id, alt_id).
    job_ends = []

    # Scan the jobs and create the relevant variables and intervals.
    for job_id in all_jobs:
        job = jobs[job_id]
        num_tasks = len(job)
        previous_end = None
        for task_id in range(num_tasks):
            task = job[task_id]

            min_duration = task[0][1]
            max_duration = task[0][1]

            num_alternatives = len(task)
            all_alternatives = range(num_alternatives)

            for alt_id in range(1, num_alternatives):
                alt_duration = task[alt_id][1]
                min_duration = min(min_duration, alt_duration)
                max_duration = max(max_duration, alt_duration)

            # Create the main interval for each operation.
            suffix_name = "_j%i_t%i" % (job_id, task_id)
            start = model.new_int_var(0, value, "start" + suffix_name)
            duration = model.new_int_var(
                min_duration, max_duration, "duration" + suffix_name
            )
            end = model.new_int_var(0, value, "end" + suffix_name)
            interval = model.new_interval_var(
                start, duration, end, "interval" + suffix_name
            )

            # Store the start for the solution.
            starts[(job_id, task_id)] = start

            # Enforce operation precedence within each job.
            if previous_end is not None:
                model.add(start >= previous_end)
            previous_end = end

            # Create optional intervals for eligible machines.
            if num_alternatives > 1:
                l_presences = []
                for alt_id in all_alternatives:
                    alt_suffix = "_j%i_t%i_a%i" % (job_id, task_id, alt_id)
                    l_presence = model.new_bool_var("presence" + alt_suffix)
                    l_start = model.new_int_var(0, value, "start" + alt_suffix)
                    l_duration = task[alt_id][1]
                    l_end = model.new_int_var(0, value, "end" + alt_suffix)
                    l_interval = model.new_optional_interval_var(
                        l_start, l_duration, l_end, l_presence, "interval" + alt_suffix
                    )
                    l_presences.append(l_presence)

                    # Link the selected alternative to the operation interval.
                    model.add(start == l_start).only_enforce_if(l_presence)
                    model.add(duration == l_duration).only_enforce_if(l_presence)
                    model.add(end == l_end).only_enforce_if(l_presence)

                    # Add the local interval to the right machine.
                    intervals_per_resources[task[alt_id][0]].append(l_interval)

                    # Store the presences for the solution.
                    presences[(job_id, task_id, alt_id)] = l_presence

                # Assign each operation to exactly one machine.
                model.add_exactly_one(l_presences)
            else:
                intervals_per_resources[task[0][0]].append(interval)
                presences[(job_id, task_id, 0)] = model.new_constant(1)

        job_ends.append(previous_end)

    # Prevent overlapping operations on the same machine.
    for machine_id in all_machines:
        intervals = intervals_per_resources[machine_id]
        if len(intervals) > 1:
            model.add_no_overlap(intervals)

    # Search for a schedule with makespan below the quality threshold.
    makespan = model.new_int_var(0, value, "makespan")
    model.add_max_equality(makespan, job_ends)
    model.add(makespan < value)

    # Use the published schedule as a search hint.
    for item in schedule:
        job_id, task_id, start, alt_id, machine_id, duration = item
        model.add_hint(starts[(job_id, task_id)], start)

        candidate_task = jobs[job_id][task_id]
        if len(candidate_task) > 1:
            for candidate_alt_id in range(len(candidate_task)):
                if candidate_alt_id == alt_id:
                    model.add_hint(presences[(job_id, task_id, candidate_alt_id)], 1)
                else:
                    model.add_hint(presences[(job_id, task_id, candidate_alt_id)], 0)

    # Solve model.
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = limit
    solver.parameters.num_search_workers = 1  # Instance-level parallelism is faster.
    status = solver.solve(model)

    # Infeasibility confirms that the candidate satisfies the quality threshold.
    if status == cp_model.INFEASIBLE:
        return "valid"
    elif status == cp_model.OPTIMAL:
        return "invalid"
    elif status == cp_model.UNKNOWN:
        return "unknown"
    else:
        raise Exception("Invalid solver status.")


def sample_Z(mu_d: int, z_star: int, lb_d: int, ub_d: int):
    """Select representative sums around the estimated transition point."""
    # Sample at exponentially increasing distances from the transition point.
    left_samples = []
    i = 0
    while z_star - 2**i > lb_d:
        left_samples.append(z_star - 2**i)
        i += 1

    right_samples = []
    i = 0
    while z_star + 2**i < ub_d:
        right_samples.append(z_star + 2**i)
        i += 1

    # Include the support endpoints, mean, and estimated transition point.
    x = [lb_d, mu_d, ub_d] + left_samples[::-1] + [z_star] + right_samples

    return sorted(set(x))


def fit_cdf(x: list, y: list, z_star: int):
    """Fit a normal CDF to the estimated consistency rates."""

    def cdf_func(s, delta, scale):
        return norm.cdf((s - (z_star + delta)) / scale)

    popt, pcov = curve_fit(cdf_func, x, y, bounds=([-np.inf, 1e-6], [np.inf, np.inf]))
    return popt[0], pcov[0, 0], popt[1], pcov[1, 1]


def fit_logistic(x: list, y: list, z_star: int):
    """Fit a logistic function to the estimated consistency rates."""

    def logistic_func(s, delta, scale):
        z = (s - (z_star + delta)) / scale
        return expit(z)

    popt, pcov = curve_fit(
        logistic_func, x, y, bounds=([-np.inf, 1e-6], [np.inf, np.inf])
    )
    return popt[0], pcov[0, 0], popt[1], pcov[1, 1]


def integration_ratio(
    mu_d: float,
    sigma_d: float,
    delta: float,
    scale: float,
    z_star: int,
    lb_d: int,
    ub_d: int,
    fit_method: str,
):
    """Estimate the fraction of consistent candidates by integration."""

    if fit_method == "norm":
        # Use the closed-form integral of the normal CDF fit.
        ratio = norm.cdf((mu_d - (z_star + delta)) / np.hypot(sigma_d, scale))
    elif fit_method == "logistic":
        # Numerically integrate the logistic fit over the support of Z.
        z = np.arange(lb_d, ub_d + 1)
        log_pdf = norm.logpdf(z, mu_d, sigma_d)
        t = (z - (z_star + delta)) / scale

        log_cdf = -np.logaddexp(0, -t)
        ratio = np.sum(np.exp(log_pdf + log_cdf))
    else:
        raise ValueError("Unknown fitting method.")

    return ratio


def compute_exact_z_distribution(
    unfixed_dims: int, unfixed_lbs: np.ndarray, unfixed_ubs: np.ndarray
):
    """Compute the exact distribution of Z by repeated PMF convolution."""
    exact_pmf = np.array([1.0])

    for i in range(unfixed_dims):
        width = unfixed_ubs[i] - unfixed_lbs[i]
        single_pmf = np.full(width + 1, 1.0 / (width + 1))
        exact_pmf = np.convolve(exact_pmf, single_pmf)

    z = np.arange(
        int(np.sum(unfixed_lbs)),
        int(np.sum(unfixed_ubs)) + 1,
    )

    return z, exact_pmf
