
import time

import numpy as np
import pandas as pd

from algorithms.traffic_model import (
    MIN_GREEN,
    MAX_GREEN,
    NUM_VARIABLES,
    calculate_cycle_length,
    is_feasible,
    repair_solution,
    fitness_function
)


# ==================================================
# SINGLE-OBJECTIVE EVOLUTION STRATEGY PARAMETERS
# ==================================================

MU = 40

LAMBDA = 40

MAX_GENERATIONS = 100

INITIAL_SIGMA = 5.0

MIN_SIGMA = 0.1

MAX_SIGMA = 20.0

TAU = 1 / np.sqrt(NUM_VARIABLES)

RANDOM_SEED = 42

SO_EVALUATION_BUDGET = MU + LAMBDA * MAX_GENERATIONS


# ==================================================
# POPULATION INITIALIZATION
# ==================================================

def initialize_population(
    traffic_volume,
    rng,
    population_size=MU,
    saturation_flow=None,
    initial_sigma=INITIAL_SIGMA
):

    if saturation_flow is None:

        raise ValueError(
            "Intersection-specific saturation flow is required."
        )

    population = []

    # Generate feasible parent solutions
    while len(population) < population_size:

        individual = rng.uniform(
            MIN_GREEN,
            MAX_GREEN,
            size=NUM_VARIABLES
        )

        if is_feasible(individual):
            population.append(individual)

    population = np.array(population)

    # Assign mutation strategy parameters
    sigmas = np.full(
        population_size,
        initial_sigma,
        dtype=float
    )

    # Evaluate initial population
    fitness_values = np.array([
        fitness_function(
            individual,
            traffic_volume,
            saturation_flow
        )
        for individual in population
    ])

    return population, sigmas, fitness_values


# ==================================================
# UNIFORM RANDOM PARENT SELECTION
# ==================================================

def select_parents(population, rng):

    return rng.choice(
        len(population),
        size=2,
        replace=False
    )


# ==================================================
# INTERMEDIATE RECOMBINATION
# ==================================================

def recombine(
    parent_1,
    parent_2,
    sigma_1,
    sigma_2
):

    # Recombine decision variables
    child = (parent_1 + parent_2) / 2

    # Recombine mutation strategy parameters
    child_sigma = (sigma_1 + sigma_2) / 2

    return child, child_sigma


# ==================================================
# MUTATION STEP SIZE SELF-ADAPTATION
# ==================================================

def adapt_sigma(sigma, rng):

    z = rng.normal(0, 1)

    # Log-normal self-adaptation
    new_sigma = sigma * np.exp(TAU * z)

    # Enforce mutation step size bounds
    new_sigma = np.clip(
        new_sigma,
        MIN_SIGMA,
        MAX_SIGMA
    )

    return float(new_sigma)


# ==================================================
# GAUSSIAN MUTATION
# ==================================================

def mutate(child, child_sigma, rng):

    # Self-adapt mutation step size
    new_sigma = adapt_sigma(
        child_sigma,
        rng
    )

    # Generate independent Gaussian perturbations
    gaussian_noise = rng.normal(
        loc=0.0,
        scale=1.0,
        size=NUM_VARIABLES
    )

    # Mutate decision variables
    mutated_child = (
        child + new_sigma * gaussian_noise
    )

    # Repair timing constraint violations
    mutated_child = repair_solution(
        mutated_child
    )

    return mutated_child, new_sigma


# ==================================================
# OFFSPRING GENERATION
# ==================================================

def generate_offspring(
    population,
    sigmas,
    traffic_volume,
    rng,
    offspring_size=LAMBDA,
    saturation_flow=None
):

    if saturation_flow is None:

        raise ValueError(
            "Intersection-specific saturation flow is required."
        )

    offspring = []

    offspring_sigmas = []

    offspring_fitness = []

    for _ in range(offspring_size):

        # Select parents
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

        # Fitness evaluation
        child_fitness = fitness_function(
            child,
            traffic_volume,
            saturation_flow
        )

        # Store offspring
        offspring.append(child)

        offspring_sigmas.append(child_sigma)

        offspring_fitness.append(child_fitness)

    return (
        np.array(offspring),
        np.array(offspring_sigmas),
        np.array(offspring_fitness)
    )


# ==================================================
# ELITIST (MU + LAMBDA) SURVIVOR SELECTION
# ==================================================

def select_survivors(
    population,
    sigmas,
    fitness_values,
    offspring,
    offspring_sigmas,
    offspring_fitness,
    population_size=MU
):

    # Combine parent and offspring populations
    combined_population = np.vstack(
        (population, offspring)
    )

    # Combine mutation strategy parameters
    combined_sigmas = np.concatenate(
        (sigmas, offspring_sigmas)
    )

    # Combine fitness values
    combined_fitness = np.concatenate(
        (fitness_values, offspring_fitness)
    )

    # Rank individuals from lowest to highest delay
    sorted_indices = np.argsort(
        combined_fitness,
        kind="stable"
    )

    # Select best mu individuals
    selected_indices = sorted_indices[
        :population_size
    ]

    return (
        combined_population[selected_indices],
        combined_sigmas[selected_indices],
        combined_fitness[selected_indices]
    )


# ==================================================
# PARAMETER VALIDATION
# ==================================================

def validate_es_parameters(
    traffic_volume,
    mu,
    lambda_,
    max_generations,
    initial_sigma,
    saturation_flow
):

    traffic_volume = np.asarray(
        traffic_volume,
        dtype=float
    )

    if traffic_volume.shape != (NUM_VARIABLES,):

        raise ValueError(
            "Exactly four traffic volumes are required."
        )

    if not np.all(np.isfinite(traffic_volume)):

        raise ValueError(
            "Traffic volumes must be finite."
        )

    if np.any(traffic_volume < 0):

        raise ValueError(
            "Traffic volumes cannot be negative."
        )

    if np.sum(traffic_volume) <= 0:

        raise ValueError(
            "Total traffic volume must be positive."
        )

    # Validate parent population size
    if not isinstance(mu, (int, np.integer)) or mu < 2:

        raise ValueError(
            "Parent population must be an integer "
            "of at least 2."
        )

    # Validate offspring population size
    if (
        not isinstance(lambda_, (int, np.integer))
        or lambda_ < 1
    ):

        raise ValueError(
            "Offspring population must be a positive integer."
        )

    # Validate number of generations
    if (
        not isinstance(max_generations, (int, np.integer))
        or max_generations < 1
    ):

        raise ValueError(
            "Maximum generations must be a positive integer."
        )

    # Validate initial mutation step size
    if (
        not np.isfinite(initial_sigma)
        or not MIN_SIGMA <= initial_sigma <= MAX_SIGMA
    ):

        raise ValueError(
            "Initial sigma must be between 0.1 and 20."
        )

    # Require explicit intersection-specific saturation flow
    if saturation_flow is None:

        raise ValueError(
            "Intersection-specific saturation flow is required."
        )

    saturation_flow = np.asarray(
        saturation_flow,
        dtype=float
    )

    # Support scalar or approach-specific saturation flow
    if saturation_flow.shape not in [
        (),
        (NUM_VARIABLES,)
    ]:

        raise ValueError(
            "Expected one saturation flow "
            "or four approach values."
        )

    if (
        not np.all(np.isfinite(saturation_flow))
        or np.any(saturation_flow <= 0)
    ):

        raise ValueError(
            "Saturation flow must be positive."
        )

    return traffic_volume


# ==================================================
# COMPLETE SINGLE-OBJECTIVE EVOLUTION STRATEGY
# ==================================================

def evolution_strategy(
    traffic_volume,
    mu=MU,
    lambda_=LAMBDA,
    max_generations=MAX_GENERATIONS,
    seed=RANDOM_SEED,
    saturation_flow=None,
    initial_sigma=INITIAL_SIGMA
):

    # Validate optimization parameters
    traffic_volume = validate_es_parameters(
        traffic_volume,
        mu,
        lambda_,
        max_generations,
        initial_sigma,
        saturation_flow
    )

    # Start execution timer
    start_time = time.perf_counter()

    # Initialize reproducible random generator
    rng = np.random.default_rng(seed)

    # Initialize parent population
    population, sigmas, fitness_values = (
        initialize_population(
            traffic_volume,
            rng,
            population_size=mu,
            saturation_flow=saturation_flow,
            initial_sigma=initial_sigma
        )
    )

    # Count initial population evaluations
    evaluations = mu

    history = []

    # Record generation 0
    history.append({
        "Generation": 0,
        "Evaluations": evaluations,
        "Best_Fitness": np.min(fitness_values),
        "Mean_Fitness": np.mean(fitness_values),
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
            offspring_fitness
        ) = generate_offspring(
            population,
            sigmas,
            traffic_volume,
            rng,
            offspring_size=lambda_,
            saturation_flow=saturation_flow
        )

        # Update fitness evaluation count
        evaluations += lambda_

        # Select survivors for next generation
        (
            population,
            sigmas,
            fitness_values
        ) = select_survivors(
            population,
            sigmas,
            fitness_values,
            offspring,
            offspring_sigmas,
            offspring_fitness,
            population_size=mu
        )

        # Record optimization history
        history.append({
            "Generation": generation,
            "Evaluations": evaluations,
            "Best_Fitness": np.min(fitness_values),
            "Mean_Fitness": np.mean(fitness_values),
            "Mean_Sigma": np.mean(sigmas)
        })

    # Identify best individual
    best_index = np.argmin(fitness_values)

    best_solution = population[best_index].copy()

    best_fitness = float(
        fitness_values[best_index]
    )

    best_sigma = float(
        sigmas[best_index]
    )

    # Calculate computational execution time
    execution_time = (
        time.perf_counter() - start_time
    )

    # Return optimization results
    return {
        "best_solution": best_solution,
        "best_fitness": best_fitness,
        "best_sigma": best_sigma,
        "cycle_length": calculate_cycle_length(
            best_solution
        ),
        "execution_time": execution_time,
        "evaluations": evaluations,
        "history": pd.DataFrame(history),
        "final_population": population,
        "final_sigmas": sigmas,
        "final_fitness": fitness_values
    }


# ==================================================
# CONVERGENCE GENERATION
# ==================================================

def convergence_generation(
    history,
    tolerance=0.01
):

    final_best = history[
        "Best_Fitness"
    ].iloc[-1]

    threshold = final_best * (
        1 + tolerance
    )

    converged = history[
        history["Best_Fitness"] <= threshold
    ]

    return int(
        converged["Generation"].iloc[0]
    )
