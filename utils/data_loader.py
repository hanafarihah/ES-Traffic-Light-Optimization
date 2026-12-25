
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from algorithms.traffic_model import (
    APPROACH_ORDER,
    get_saturation_flow
)


# ==================================================
# PROJECT PATH CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

VALID_INTERSECTIONS = (1, 2)


# ==================================================
# EXPECTED CSV DATA FILES
# ==================================================

EXPECTED_DATA_FILES = [

    # Traffic data
    "traffic_data.csv",

    # Single-objective results
    "single_objective_results.csv",
    "approach_delay_results.csv",

    # Single-objective convergence
    "single_convergence_1.csv",
    "single_convergence_2.csv",

    # Single-objective statistical analysis
    "independent_runs.csv",
    "statistical_summary.csv",

    # Saturation flow sensitivity
    "sensitivity_runs.csv",
    "sensitivity_summary.csv",

    # Numerical accuracy analysis
    "ES_accuracy_comparison.csv",
    "ES_accuracy_independent_runs.csv",
    "ES_accuracy_summary.csv",

    # Pareto front results
    "pareto_front_1.csv",
    "pareto_front_2.csv",

    # Representative Pareto solutions
    "representative_solutions_1.csv",
    "representative_solutions_2.csv",

    # Multi-objective comparison
    "multi_objective_comparison.csv",
    "tradeoff_analysis.csv",

    # Multi-objective convergence
    "multi_convergence_1.csv",
    "multi_convergence_2.csv",

    # Multi-objective statistical analysis
    "mo_independent_runs.csv",
    "mo_statistical_summary.csv",
    "mo_all_pareto_solutions.csv"

]


# ==================================================
# INTERSECTION VALIDATION
# ==================================================

def validate_intersection(intersection):

    if intersection not in VALID_INTERSECTIONS:

        raise ValueError(
            "Intersection must be either 1 or 2."
        )

    return int(intersection)


# ==================================================
# DATA FILE AVAILABILITY
# ==================================================

def check_data_files():

    missing_files = [

        filename

        for filename in EXPECTED_DATA_FILES

        if not (DATA_DIR / filename).is_file()

    ]

    available_files = [

        filename

        for filename in EXPECTED_DATA_FILES

        if (DATA_DIR / filename).is_file()

    ]

    return {

        "expected_files": len(EXPECTED_DATA_FILES),

        "available_files": len(available_files),

        "missing_files": missing_files,

        "all_files_available": len(missing_files) == 0

    }


# ==================================================
# GENERAL CSV LOADER
# ==================================================

@st.cache_data(show_spinner=False)
def load_csv(filename, required=True):

    filepath = DATA_DIR / filename

    if not filepath.is_file():

        if required:

            raise FileNotFoundError(
                f"Data file not found: {filepath}"
            )

        return pd.DataFrame()

    return pd.read_csv(filepath)


# ==================================================
# TRAFFIC DATA
# ==================================================

def load_traffic_data():

    df = load_csv("traffic_data.csv")

    required_columns = [

        "intersection",
        "approach",
        "total_veh_h",
        "green_s"

    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            "Missing traffic data columns: "
            + ", ".join(missing_columns)
        )

    return df


# ==================================================
# INTERSECTION TRAFFIC DATA
# ==================================================

def get_intersection_data(intersection):

    intersection = validate_intersection(
        intersection
    )

    df = load_traffic_data()

    intersection_df = df[
        df["intersection"] == intersection
    ].copy()

    if intersection_df.empty:

        raise ValueError(
            f"No traffic data found for "
            f"Intersection {intersection}."
        )

    # Standardize approach labels
    intersection_df["approach"] = (

        intersection_df["approach"]
        .astype(str)
        .str.strip()
        .str.upper()

    )

    # Validate approach records
    if intersection_df["approach"].duplicated().any():

        raise ValueError(
            f"Duplicate approach records found "
            f"for Intersection {intersection}."
        )

    missing_approaches = [

        approach

        for approach in APPROACH_ORDER

        if approach not in
        intersection_df["approach"].values

    ]

    if missing_approaches:

        raise ValueError(
            f"Missing approaches for "
            f"Intersection {intersection}: "
            + ", ".join(missing_approaches)
        )

    unexpected_approaches = [

        approach

        for approach in intersection_df["approach"]

        if approach not in APPROACH_ORDER

    ]

    if unexpected_approaches:

        raise ValueError(
            "Unexpected traffic approaches: "
            + ", ".join(unexpected_approaches)
        )

    # Maintain consistent decision variable ordering
    # NB, SB, WB, EB
    intersection_df = (

        intersection_df
        .set_index("approach")
        .loc[APPROACH_ORDER]
        .reset_index()

    )

    # Extract traffic volumes
    traffic_volume = intersection_df[
        "total_veh_h"
    ].to_numpy(dtype=float)

    # Extract original signal timings
    original_green = intersection_df[
        "green_s"
    ].to_numpy(dtype=float)

    # Validate traffic volumes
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
            "Total traffic demand must be positive."
        )

    # Validate original signal timings
    if not np.all(np.isfinite(original_green)):

        raise ValueError(
            "Original green times must be finite."
        )

    if np.any(original_green <= 0):

        raise ValueError(
            "Original green times must be positive."
        )

    # Original timings are intentionally not
    # restricted to the optimization bounds.
    # They represent the existing traffic condition.

    return (
        intersection_df,
        traffic_volume,
        original_green
    )


# ==================================================
# INTERSECTION SATURATION FLOW
# ==================================================

def get_intersection_saturation_flow(intersection):

    intersection = validate_intersection(
        intersection
    )

    return get_saturation_flow(intersection)


# ==================================================
# SINGLE-OBJECTIVE RESULTS
# ==================================================

def load_single_objective_results():

    return load_csv(
        "single_objective_results.csv"
    )


def load_approach_results():

    return load_csv(
        "approach_delay_results.csv"
    )


# ==================================================
# MULTI-OBJECTIVE RESULTS
# ==================================================

def load_pareto_front(intersection):

    intersection = validate_intersection(
        intersection
    )

    return load_csv(
        f"pareto_front_{intersection}.csv"
    )


def load_representatives(intersection):

    intersection = validate_intersection(
        intersection
    )

    return load_csv(
        f"representative_solutions_{intersection}.csv"
    )


def load_multi_objective_comparison():

    return load_csv(
        "multi_objective_comparison.csv"
    )


def load_tradeoff_results():

    return load_csv(
        "tradeoff_analysis.csv",
        required=False
    )


# ==================================================
# CONVERGENCE HISTORY
# ==================================================

def load_convergence(intersection, mode="single"):

    intersection = validate_intersection(
        intersection
    )

    if mode not in ("single", "multi"):

        raise ValueError(
            "Mode must be 'single' or 'multi'."
        )

    return load_csv(
        f"{mode}_convergence_{intersection}.csv"
    )


# ==================================================
# SINGLE-OBJECTIVE STATISTICAL ANALYSIS
# ==================================================

def load_independent_runs():

    return load_csv(
        "independent_runs.csv",
        required=False
    )


def load_statistical_summary():

    return load_csv(
        "statistical_summary.csv",
        required=False
    )


# ==================================================
# MULTI-OBJECTIVE STATISTICAL ANALYSIS
# ==================================================

def load_mo_independent_runs():

    return load_csv(
        "mo_independent_runs.csv",
        required=False
    )


def load_mo_statistical_summary():

    return load_csv(
        "mo_statistical_summary.csv",
        required=False
    )


def load_all_pareto_solutions():

    return load_csv(
        "mo_all_pareto_solutions.csv",
        required=False
    )


# ==================================================
# SATURATION FLOW SENSITIVITY
# ==================================================

def load_sensitivity_runs():

    return load_csv(
        "sensitivity_runs.csv",
        required=False
    )


def load_sensitivity_summary():

    return load_csv(
        "sensitivity_summary.csv",
        required=False
    )


# ==================================================
# NUMERICAL ACCURACY ANALYSIS
# ==================================================

def load_accuracy_comparison():

    return load_csv(
        "ES_accuracy_comparison.csv",
        required=False
    )


def load_accuracy_runs():

    return load_csv(
        "ES_accuracy_independent_runs.csv",
        required=False
    )


def load_accuracy_summary():

    return load_csv(
        "ES_accuracy_summary.csv",
        required=False
    )
