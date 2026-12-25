
import numpy as np


# ==================================================
# TRAFFIC SIGNAL CONSTRAINTS
# ==================================================

MIN_GREEN = 8
MAX_GREEN = 45

MIN_CYCLE = 60
MAX_CYCLE = 180

YELLOW_TIME = 3
ALL_RED_TIME = 2

NUM_PHASES = 4
NUM_VARIABLES = 4

TOTAL_CLEARANCE_TIME = NUM_PHASES * (
    YELLOW_TIME + ALL_RED_TIME
)

MIN_TOTAL_GREEN = MIN_CYCLE - TOTAL_CLEARANCE_TIME

MAX_TOTAL_GREEN = MAX_CYCLE - TOTAL_CLEARANCE_TIME

APPROACH_ORDER = ["NB", "SB", "WB", "EB"]


# ==================================================
# HCM TRAFFIC MODEL PARAMETERS
# ==================================================

ANALYSIS_PERIOD = 0.25

DELAY_FACTOR = 0.5

UPSTREAM_FACTOR = 1.0

SATURATION_FLOW_PER_LANE = 1800

# Assumed effective lanes per approach
ASSUMED_EFFECTIVE_LANES_1 = 2
ASSUMED_EFFECTIVE_LANES_2 = 3

# Intersection-specific saturation flow
SATURATION_FLOW_1 = (
    SATURATION_FLOW_PER_LANE
    * ASSUMED_EFFECTIVE_LANES_1
)

SATURATION_FLOW_2 = (
    SATURATION_FLOW_PER_LANE
    * ASSUMED_EFFECTIVE_LANES_2
)

# Intersection-specific saturation flow mapping
SATURATION_FLOWS = {
    1: SATURATION_FLOW_1,
    2: SATURATION_FLOW_2
}

# Intersection-specific effective lane mapping
EFFECTIVE_LANES = {
    1: ASSUMED_EFFECTIVE_LANES_1,
    2: ASSUMED_EFFECTIVE_LANES_2
}

# Temporary backward compatibility for existing imports
# Remove after all dependent modules have been updated
ASSUMED_EFFECTIVE_LANES = ASSUMED_EFFECTIVE_LANES_2
SATURATION_FLOW = SATURATION_FLOW_2


# ==================================================
# INTERSECTION-SPECIFIC SATURATION FLOW
# ==================================================

def get_saturation_flow(intersection):

    if intersection not in SATURATION_FLOWS:

        raise ValueError(
            "Intersection must be 1 or 2."
        )

    return SATURATION_FLOWS[intersection]


# ==================================================
# CYCLE LENGTH
# ==================================================

def calculate_cycle_length(green_times):

    return float(
        np.sum(green_times) + TOTAL_CLEARANCE_TIME
    )


# ==================================================
# CONSTRAINT VALIDATION
# ==================================================

def is_feasible(green_times):

    green_times = np.asarray(
        green_times,
        dtype=float
    )

    # Validate decision vector
    if green_times.shape != (NUM_VARIABLES,):
        return False

    if not np.all(np.isfinite(green_times)):
        return False

    # Validate green time bounds
    if np.any(green_times < MIN_GREEN):
        return False

    if np.any(green_times > MAX_GREEN):
        return False

    # Validate cycle length
    cycle = calculate_cycle_length(green_times)

    if cycle < MIN_CYCLE or cycle > MAX_CYCLE:
        return False

    return True


# ==================================================
# CONSTRAINT REPAIR
# ==================================================

def repair_solution(green_times):

    green_times = np.asarray(
        green_times,
        dtype=float
    ).copy()

    if green_times.shape != (NUM_VARIABLES,):
        raise ValueError("Expected four green times.")

    if not np.all(np.isfinite(green_times)):
        raise ValueError("Green times must be finite.")

    # Enforce individual green time bounds
    green_times = np.clip(
        green_times,
        MIN_GREEN,
        MAX_GREEN
    )

    total_green = np.sum(green_times)

    # Repair cycle length below minimum
    if total_green < MIN_TOTAL_GREEN:

        deficit = (
            MIN_TOTAL_GREEN - total_green + 1e-8
        )

        available = MAX_GREEN - green_times

        green_times += (
            deficit * available / np.sum(available)
        )

    # Repair cycle length above maximum
    elif total_green > MAX_TOTAL_GREEN:

        excess = (
            total_green - MAX_TOTAL_GREEN + 1e-8
        )

        available = green_times - MIN_GREEN

        green_times -= (
            excess * available / np.sum(available)
        )

    return np.clip(
        green_times,
        MIN_GREEN,
        MAX_GREEN
    )


# ==================================================
# SIMPLIFIED HCM DELAY MODEL
# ==================================================

def calculate_hcm_delay(
    green_times,
    traffic_volume,
    saturation_flow
):

    green_times = np.asarray(
        green_times,
        dtype=float
    )

    traffic_volume = np.asarray(
        traffic_volume,
        dtype=float
    )

    saturation_flow = np.asarray(
        saturation_flow,
        dtype=float
    )

    # Validate traffic model inputs
    if green_times.shape != (NUM_VARIABLES,):
        raise ValueError("Expected four green times.")

    if traffic_volume.shape != (NUM_VARIABLES,):
        raise ValueError("Expected four traffic volumes.")

    if not np.all(np.isfinite(green_times)):
        raise ValueError("Invalid green times.")

    if not np.all(np.isfinite(traffic_volume)):
        raise ValueError("Invalid traffic volumes.")

    if np.any(green_times <= 0):
        raise ValueError("Green times must be positive.")

    if np.any(traffic_volume < 0):
        raise ValueError("Traffic volumes cannot be negative.")

    if saturation_flow.shape not in [(), (NUM_VARIABLES,)]:
        raise ValueError("Invalid saturation flow dimensions.")

    if (
        not np.all(np.isfinite(saturation_flow))
        or np.any(saturation_flow <= 0)
    ):
        raise ValueError("Saturation flow must be positive.")

    # Calculate cycle length
    cycle = calculate_cycle_length(green_times)

    # Green time proportion
    green_ratio = green_times / cycle

    # Approach capacity
    capacity = saturation_flow * green_ratio

    # Degree of saturation
    X = traffic_volume / capacity

    # Uniform delay
    d1 = (
        cycle * (1 - green_ratio) ** 2
    ) / (
        2 * (
            1 - np.minimum(1, X) * green_ratio
        )
    )

    # Incremental delay
    d2 = 900 * ANALYSIS_PERIOD * (
        (X - 1)
        + np.sqrt(
            (X - 1) ** 2
            + (
                8
                * DELAY_FACTOR
                * UPSTREAM_FACTOR
                * X
            ) / (
                capacity * ANALYSIS_PERIOD
            )
        )
    )

    # Total delay for each approach
    total_delay = d1 + d2

    # Zero demand means no experienced vehicle delay
    total_delay = np.where(
        traffic_volume > 0,
        total_delay,
        0.0
    )

    return total_delay


# ==================================================
# TRAFFIC-VOLUME-WEIGHTED AVERAGE DELAY
# ==================================================

def calculate_average_delay(
    green_times,
    traffic_volume,
    saturation_flow
):

    approach_delays = calculate_hcm_delay(
        green_times,
        traffic_volume,
        saturation_flow
    )

    if np.sum(traffic_volume) <= 0:

        raise ValueError(
            "Total traffic demand must be positive."
        )

    return float(
        np.average(
            approach_delays,
            weights=traffic_volume
        )
    )


# ==================================================
# SINGLE-OBJECTIVE FITNESS FUNCTION
# ==================================================

def fitness_function(
    green_times,
    traffic_volume,
    saturation_flow
):

    if not is_feasible(green_times):

        return np.inf

    return calculate_average_delay(
        green_times,
        traffic_volume,
        saturation_flow
    )


# ==================================================
# MULTI-OBJECTIVE FITNESS FUNCTION
# ==================================================

def multi_objective_fitness(
    green_times,
    traffic_volume,
    saturation_flow
):

    if not is_feasible(green_times):

        return np.array([np.inf, np.inf])

    approach_delays = calculate_hcm_delay(
        green_times,
        traffic_volume,
        saturation_flow
    )

    if np.sum(traffic_volume) <= 0:

        raise ValueError(
            "Total traffic demand must be positive."
        )

    # Objective 1: Average vehicle delay
    f1 = np.average(
        approach_delays,
        weights=traffic_volume
    )

    # Objective 2: Maximum approach delay
    f2 = np.max(approach_delays)

    return np.array([f1, f2])


# ==================================================
# DEGREE OF SATURATION
# ==================================================

def calculate_degree_of_saturation(
    green_times,
    traffic_volume,
    saturation_flow
):

    green_times = np.asarray(
        green_times,
        dtype=float
    )

    traffic_volume = np.asarray(
        traffic_volume,
        dtype=float
    )

    # Reuse the traffic model's input validation
    calculate_hcm_delay(
        green_times,
        traffic_volume,
        saturation_flow
    )

    cycle = calculate_cycle_length(green_times)

    capacity = (
        np.asarray(saturation_flow)
        * green_times / cycle
    )

    return traffic_volume / capacity


# ==================================================
# PERFORMANCE IMPROVEMENT
# ==================================================

def calculate_improvement(baseline, optimized):

    if baseline == 0:
        return 0.0

    return float(
        (baseline - optimized) / baseline * 100
    )
