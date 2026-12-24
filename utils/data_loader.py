from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st


# ==================================================
# PROJECT PATH CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

# Support both current and future directory structures
DATA_DIR = BASE_DIR / "data" 

if not DATA_DIR.is_dir():
    DATA_DIR = BASE_DIR / "data"


APPROACH_ORDER = ["NB", "SB", "WB", "EB"]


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

    return load_csv("traffic_data.csv")


def get_intersection_data(intersection):

    df = load_traffic_data()

    intersection_df = df[
        df["intersection"] == intersection
    ].copy()

    # Maintain consistent approach ordering
    intersection_df = (
        intersection_df
        .set_index("approach")
        .loc[APPROACH_ORDER]
        .reset_index()
    )

    traffic_volume = intersection_df[
        "total_veh_h"
    ].to_numpy(dtype=float)

    original_green = intersection_df[
        "green_s"
    ].to_numpy(dtype=float)

    return intersection_df, traffic_volume, original_green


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

    return load_csv(
        f"pareto_front_{intersection}.csv"
    )


def load_representatives(intersection):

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

    if mode not in ("single", "multi"):

        raise ValueError(
            "Mode must be 'single' or 'multi'."
        )

    return load_csv(
        f"{mode}_convergence_{intersection}.csv"
    )


# ==================================================
# STATISTICAL ANALYSIS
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
