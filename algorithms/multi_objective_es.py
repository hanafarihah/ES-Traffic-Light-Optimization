
import time

import numpy as np
import pandas as pd

from algorithms.traffic_model import (
    MIN_GREEN,
    MAX_GREEN,
    NUM_VARIABLES,
    calculate_cycle_length,
    is_feasible,
    multi_objective_fitness
)

from algorithms.single_objective_es import (
    INITIAL_SIGMA,
    RANDOM_SEED,
    select_parents,
    recombine,
    mutate,
    validate_es_parameters
)


# ==================================================
# MULTI-OBJECTIVE ES PARAMETERS
# ==================================================

MO_MU = 40

MO_LAMBDA = 40

MO_MAX_GENERATIONS = 300

MO_EVALUATION_BUDGET = (
    MO_MU + MO_LAMBDA * MO_MAX_GENERATIONS
)

HYPERVOLUME_REFERENCE_POINT = (1.0, 1.0)

# Compatibility aliases
MU = MO_MU
LAMBDA = MO_LAMBDA
MAX_GENERATIONS = MO_MAX_GENERATIONS


# ==================================================
# PARETO DOMINANCE
# ==================================================

def dominates(solution_a, solution_b):

    solution_a = np.asarray(solution_a)
    solution_b = np.asarray(solution_b)

    no_worse = np.all(
        solution_a <= solution_b
    )

    strictly_better = np.any(
        solution_a < solution_b
    )

    return bool(no_worse and strictly_better)


# ==================================================
# NON-DOMINATED SORTING
# ==================================================

def non_dominated_sort(objective_values):

    objective_values = np.asarray(
        objective_values,
        dtype=float
    )

    n = len(objective_values)

    no_worse = np.all(
        objective_values[:, None, :]
        <= objective_values[None, :, :],
        axis=2
    )

    strictly_better = np.any(
        objective_values[:, None, :]
        < objective_values[None, :, :],
        axis=2
    )

    dominance_matrix = (
        no_worse & strictly_better
    )

    domination_count = dominance_matrix.sum(
        axis=0
    ).astype(int)

    ranks = np.zeros(n, dtype=int)

    fronts = []

    current_front = np.where(
        domination_count == 0
    )[0]

    rank = 1

    while len(current_front) > 0:

        fronts.append(current_front)

        ranks[current_front] = rank

        domination_count -= dominance_matrix[
            current_front
        ].sum(axis=0)

        current_front = np.where(
            (domination_count == 0)
            & (ranks == 0)
        )[0]

        rank += 1

    return fronts, ranks


# ==================================================
# CROWDING DISTANCE
# ==================================================

def crowding_distance(objective_values):

    objective_values = np.asarray(
        objective_values,
        dtype=float
    )

    n = len(objective_values)

    distances = np.zeros(n)

    if n <= 2:

        return np.full(n, np.inf)

    num_objectives = objective_values.shape[1]

    for m in range(num_objectives):

        sorted_indices = np.argsort(
            objective_values[:, m],
            kind="stable"
        )

        minimum = objective_values[
            sorted_indices[0], m
        ]

        maximum = objective_values[
            sorted_indices[-1], m
        ]

        objective_range = maximum - minimum

        if objective_range == 0:

            continue

        # Preserve extreme solutions
        distances[sorted_indices[0]] = np.inf

        distances[sorted_indices[-1]] = np.inf

        for i in range(1, n - 1):

            previous_value = objective_values[
                sorted_indices[i - 1], m
            ]

            next_value = objective_values[
                sorted_indices[i + 1], m
            ]

            distances[sorted_indices[i]] += (
                (next_value - previous_value)
                / objective_range
            )

    return distances


# ==================================================
# PARETO-BASED SURVIVOR INDICES
# ==================================================

def select_pareto_indices(
    objective_values,
    population_size=MO_MU
):

    objective_values = np.asarray(
        objective_values,
        dtype=float
    )

    # Exclude invalid objective values
    valid_indices = np.where(
        np.all(
            np.isfinite(objective_values),
            axis=1
        )
    )[0]

    if len(valid_indices) < population_size:

        raise ValueError(
            "Insufficient feasible candidates."
        )

    fronts, ranks = non_dominated_sort(
        objective_values[valid_indices]
    )

    selected_indices = []

    for front in fronts:

        actual_front = valid_indices[front]

        remaining_slots = (
            population_size
            - len(selected_indices)
        )

        if remaining_slots == 0:

            break

        # Include complete Pareto front
        if len(actual_front) <= remaining_slots:

            selected_indices.extend(
                actual_front
            )

        # Use crowding distance for partial front
        else:

            distances = crowding_distance(
                objective_values[actual_front]
            )

            sorted_indices = np.argsort(
                -distances,
                kind="stable"
            )

            selected_indices.extend(
                actual_front[
                    sorted_indices[:remaining_slots]
                ]
            )

            break

    return np.array(
        selected_indices,
        dtype=int
    )


# ==================================================
# MULTI-OBJECTIVE SURVIVOR SELECTION
# ==================================================

def select_multi_objective_survivors(
    population,
    sigmas,
    objective_values,
    offspring,
    offspring_sigmas,
    offspring_objectives,
    population_size=MO_MU
):

    # Combine parents and offspring
    combined_population = np.vstack(
        (population, offspring)
    )

    combined_sigmas = np.concatenate(
        (sigmas, offspring_sigmas)
    )

    combined_objectives = np.vstack(
        (objective_values, offspring_objectives)
    )

    # Select survivors based on Pareto rank
    # and crowding distance
    selected_indices = select_pareto_indices(
        combined_objectives,
        population_size
    )

    return (
        combined_population[selected_indices],
        combined_sigmas[selected_indices],
        combined_objectives[selected_indices],
        selected_indices
    )


# ==================================================
# MULTI-OBJECTIVE POPULATION INITIALIZATION
# ==================================================

def initialize_multi_objective_population(
    traffic_volume,
    rng,
    population_size=MO_MU,
    saturation_flow=None,
    initial_sigma=INITIAL_SIGMA
):

    if saturation_flow is None:

        raise ValueError(
            "Saturation flow must be explicitly provided "
            "for the selected intersection."
        )

    population = []

    while len(population) < population_size:

        individual = rng.uniform(
            MIN_GREEN,
            MAX_GREEN,
            size=NUM_VARIABLES
        )

        if is_feasible(individual):

            population.append(individual)

    population = np.array(population)

    sigmas = np.full(
        population_size,
        initial_sigma,
        dtype=float
    )

    objective_values = np.array([

        multi_objective_fitness(
            individual,
            traffic_volume,
            saturation_flow
        )

        for individual in population

    ])

    return population, sigmas, objective_values


# ==================================================
# MULTI-OBJECTIVE OFFSPRING GENERATION
# ==================================================

def generate_multi_objective_offspring(
    population,
    sigmas,
    traffic_volume,
    rng,
    offspring_size=MO_LAMBDA,
    saturation_flow=None
):

    if saturation_flow is None:

        raise ValueError(
            "Saturation flow must be explicitly provided "
            "for the selected intersection."
        )

    offspring = []

    offspring_sigmas = []

    offspring_objectives = []

    for _ in range(offspring_size):

        # Uniform random parent selection
        index_1, index_2 = select_parents(
            population,
            rng
        )

        # Intermediate recombination
        child, child_sigma = recombine(
            population[index_1],
            population[index_2],
            sigmas[index_1],
            sigmas[index_2]
        )

        # Self-adaptive Gaussian mutation
        child, child_sigma = mutate(
            child,
            child_sigma,
            rng
        )

        # Evaluate both objectives:
        # 1. Traffic-volume-weighted average delay
        # 2. Maximum approach delay
        child_objectives = multi_objective_fitness(
            child,
            traffic_volume,
            saturation_flow
        )

        offspring.append(child)

        offspring_sigmas.append(child_sigma)

        offspring_objectives.append(
            child_objectives
        )

    return (
        np.array(offspring),
        np.array(offspring_sigmas),
        np.array(offspring_objectives)
    )


# ==================================================
# COMPLETE MULTI-OBJECTIVE EVOLUTION STRATEGY
# ==================================================

def multi_objective_evolution_strategy(
    traffic_volume,
    mu=MO_MU,
    lambda_=MO_LAMBDA,
    max_generations=MO_MAX_GENERATIONS,
    seed=RANDOM_SEED,
    saturation_flow=None,
    initial_sigma=INITIAL_SIGMA
):

    # Validate algorithm parameters
    traffic_volume = validate_es_parameters(
        traffic_volume,
        mu,
        lambda_,
        max_generations,
        initial_sigma,
        saturation_flow
    )

    start_time = time.perf_counter()

    rng = np.random.default_rng(seed)

    # Initialize parent population
    population, sigmas, objectives = (
        initialize_multi_objective_population(
            traffic_volume,
            rng,
            population_size=mu,
            saturation_flow=saturation_flow,
            initial_sigma=initial_sigma
        )
    )

    history = []

    # Include initial population evaluations
    evaluations = mu

    fronts, ranks = non_dominated_sort(
        objectives
    )

    # Record initial generation
    history.append({

        "Generation": 0,

        "Evaluations": evaluations,

        "Best_Average_Delay": np.min(
            objectives[:, 0]
        ),

        "Best_Maximum_Delay": np.min(
            objectives[:, 1]
        ),

        "Mean_Average_Delay": np.mean(
            objectives[:, 0]
        ),

        "Mean_Maximum_Delay": np.mean(
            objectives[:, 1]
        ),

        "Pareto_Front_Size": len(fronts[0]),

        "Mean_Sigma": np.mean(sigmas)

    })

    # Evolution process
    for generation in range(
        1,
        max_generations + 1
    ):

        # Generate offspring
        (
            offspring,
            offspring_sigmas,
            offspring_objectives

        ) = generate_multi_objective_offspring(
            population,
            sigmas,
            traffic_volume,
            rng,
            offspring_size=lambda_,
            saturation_flow=saturation_flow
        )

        # Each offspring counts as one
        # fitness evaluation
        evaluations += lambda_

        # Elitist (mu + lambda) survivor selection
        (
            population,
            sigmas,
            objectives,
            selected_indices

        ) = select_multi_objective_survivors(
            population,
            sigmas,
            objectives,
            offspring,
            offspring_sigmas,
            offspring_objectives,
            population_size=mu
        )

        # Obtain updated Pareto front
        fronts, ranks = non_dominated_sort(
            objectives
        )

        # Record generation history
        history.append({

            "Generation": generation,

            "Evaluations": evaluations,

            "Best_Average_Delay": np.min(
                objectives[:, 0]
            ),

            "Best_Maximum_Delay": np.min(
                objectives[:, 1]
            ),

            "Mean_Average_Delay": np.mean(
                objectives[:, 0]
            ),

            "Mean_Maximum_Delay": np.mean(
                objectives[:, 1]
            ),

            "Pareto_Front_Size": len(fronts[0]),

            "Mean_Sigma": np.mean(sigmas)

        })

    # Extract final approximate Pareto front
    fronts, ranks = non_dominated_sort(
        objectives
    )

    pareto_indices = fronts[0]

    execution_time = (
        time.perf_counter() - start_time
    )

    return {

        "pareto_solutions": (
            population[pareto_indices].copy()
        ),

        "pareto_objectives": (
            objectives[pareto_indices].copy()
        ),

        "pareto_sigmas": (
            sigmas[pareto_indices].copy()
        ),

        "pareto_front_size": len(pareto_indices),

        "final_population": population,

        "final_objectives": objectives,

        "final_sigmas": sigmas,

        "history": pd.DataFrame(history),

        "execution_time": execution_time,

        "evaluations": evaluations

    }


# ==================================================
# CREATE PARETO RESULT DATAFRAME
# ==================================================

def create_pareto_dataframe(result):

    pareto_df = pd.DataFrame(
        result["pareto_solutions"],
        columns=["NB", "SB", "WB", "EB"]
    )

    pareto_df["Cycle_Length"] = [

        calculate_cycle_length(individual)

        for individual in result["pareto_solutions"]

    ]

    pareto_df["Average_Delay"] = (
        result["pareto_objectives"][:, 0]
    )

    pareto_df["Maximum_Delay"] = (
        result["pareto_objectives"][:, 1]
    )

    pareto_df["Sigma"] = result["pareto_sigmas"]

    return pareto_df.sort_values(
        "Average_Delay"
    ).reset_index(drop=True)


# ==================================================
# REPRESENTATIVE PARETO SOLUTIONS
# ==================================================

def select_representative_solutions(
    pareto_df,
    efficiency_weight=0.5
):

    if pareto_df.empty:

        raise ValueError(
            "Pareto front must not be empty."
        )

    if not 0 <= efficiency_weight <= 1:

        raise ValueError(
            "Efficiency weight must be between 0 and 1."
        )

    pareto_df = pareto_df.copy()

    objectives = pareto_df[
        ["Average_Delay", "Maximum_Delay"]
    ].to_numpy()

    # Efficiency-oriented solution
    efficiency_index = np.argmin(
        objectives[:, 0]
    )

    # Fairness-oriented solution
    fairness_index = np.argmin(
        objectives[:, 1]
    )

    # Normalize objectives
    ideal_point = np.min(
        objectives,
        axis=0
    )

    maximum_values = np.max(
        objectives,
        axis=0
    )

    objective_ranges = (
        maximum_values - ideal_point
    )

    objective_ranges = np.where(
        objective_ranges == 0,
        1.0,
        objective_ranges
    )

    normalized = (
        objectives - ideal_point
    ) / objective_ranges

    # Weighted ideal-point distance
    weights = np.array([

        2 * efficiency_weight,

        2 * (1 - efficiency_weight)

    ])

    distances = np.sqrt(

        np.sum(
            weights * normalized ** 2,
            axis=1
        )

    )

    # Balanced solution
    balanced_index = np.argmin(distances)

    pareto_df["Ideal_Distance"] = distances

    representatives = pareto_df.iloc[
        [
            efficiency_index,
            balanced_index,
            fairness_index
        ]
    ].copy()

    representatives.insert(
        0,
        "Solution_Type",
        [
            "Efficiency-oriented",
            "Balanced",
            "Fairness-oriented"
        ]
    )

    return representatives.reset_index(
        drop=True
    )


# ==================================================
# TWO-DIMENSIONAL HYPERVOLUME
# ==================================================

def calculate_hypervolume_2d(
    objective_values,
    reference_point=HYPERVOLUME_REFERENCE_POINT
):

    points = np.asarray(
        objective_values,
        dtype=float
    )

    reference = np.asarray(
        reference_point,
        dtype=float
    )

    if points.size == 0:

        return 0.0

    if points.ndim != 2 or points.shape[1] != 2:

        raise ValueError(
            "Expected an objective matrix with two columns."
        )

    if (
        reference.shape != (2,)
        or not np.all(np.isfinite(reference))
    ):

        raise ValueError(
            "Invalid hypervolume reference point."
        )

    # Retain finite points within reference bounds
    valid = (

        np.all(np.isfinite(points), axis=1)

        & np.all(points <= reference, axis=1)

    )

    points = points[valid]

    if len(points) == 0:

        return 0.0

    # Sort by the first objective
    points = points[

        np.argsort(
            points[:, 0],
            kind="stable"
        )

    ]

    hypervolume = 0.0

    previous_y = reference[1]

    for x, y in points:

        if y < previous_y:

            width = reference[0] - x

            height = previous_y - y

            hypervolume += width * height

            previous_y = y

    return float(hypervolume)


# ==================================================
# BASELINE-NORMALIZED HYPERVOLUME
# ==================================================

def calculate_normalized_hypervolume(
    objective_values,
    baseline_average_delay,
    baseline_maximum_delay
):

    objective_values = np.asarray(
        objective_values,
        dtype=float
    )

    baseline_objectives = np.array(
        [
            baseline_average_delay,
            baseline_maximum_delay
        ],
        dtype=float
    )

    if (
        baseline_objectives.shape != (2,)
        or not np.all(np.isfinite(baseline_objectives))
        or np.any(baseline_objectives <= 0)
    ):

        raise ValueError(
            "Baseline delays must be finite and positive."
        )

    if objective_values.size == 0:

        return 0.0

    if (
        objective_values.ndim != 2
        or objective_values.shape[1] != 2
    ):

        raise ValueError(
            "Expected an objective matrix with two columns."
        )

    # Normalize both objectives using
    # existing signal timing delays
    normalized_objectives = (
        objective_values / baseline_objectives
    )

    # Common group reference point: (1, 1)
    return calculate_hypervolume_2d(
        normalized_objectives,
        reference_point=HYPERVOLUME_REFERENCE_POINT
    )
