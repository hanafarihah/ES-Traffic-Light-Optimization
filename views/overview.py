import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    get_intersection_data,
    load_multi_objective_comparison
)

from algorithms.traffic_model import (
    MIN_GREEN,
    MAX_GREEN,
    MIN_CYCLE,
    MAX_CYCLE,
    TOTAL_CLEARANCE_TIME,
    APPROACH_ORDER,
    EFFECTIVE_LANES,
    SATURATION_FLOW_PER_LANE,
    get_saturation_flow
)


# ==================================================
# DASHBOARD COLORS
# ==================================================

BLUE = "#1D4ED8"

GREEN = "#16A34A"

ORANGE = "#D97706"

GRAY = "#94A3B8"



# ==================================================
# OVERVIEW PAGE
# ==================================================

def render(intersection):

    # Load selected intersection data
    (
        traffic_df,
        traffic_volume,
        original_green
    ) = get_intersection_data(intersection)

    saturation_flow = get_saturation_flow(intersection)
    effective_lanes = EFFECTIVE_LANES[intersection]

    # Load optimization comparison results
    comparison = load_multi_objective_comparison()

    comparison = comparison[
        comparison["Intersection"] == intersection
    ].copy()

    # Extract representative schedules
    baseline = comparison[
        comparison["Method"] == "Existing Timing"
    ].iloc[0]

    single_es = comparison[
        comparison["Method"] == "Single-objective ES"
    ].iloc[0]

    # ==================================================
    # PROJECT INTRODUCTION
    # ==================================================

    st.subheader(
        f"Intersection {intersection} — Overview"
    )

    st.write(
        "Optimize traffic signal green durations "
        "using Evolution Strategy to minimize "
        "average vehicle delay and maximum "
        "approach delay."
    )


    # ==================================================
    # KEY PERFORMANCE INDICATORS
    # ==================================================

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Existing Average Delay",
        f"{baseline['Average_Delay']:.2f} s/veh"
    )

    col2.metric(
        "Optimized Average Delay",
        f"{single_es['Average_Delay']:.2f} s/veh",
        delta=(
            f"{single_es['Average_Delay'] - baseline['Average_Delay']:.2f} s/veh"
        ),
        delta_color="inverse"
    )

    col3.metric(
        "Average Delay Reduction",
        f"{single_es['Average_Reduction_pct']:.2f}%"
    )

    col4.metric(
        "Optimized Cycle Length",
        f"{single_es['Cycle_Length']:.2f} s",
        delta=(
            f"{single_es['Cycle_Length'] - baseline['Cycle_Length']:.2f} s"
        ),
        delta_color="inverse"
    )

    st.caption(
        "Performance indicators are based on the "
        "precomputed single-objective ES results "
        "from the Google Colab experiments."
    )

    st.divider()


    # ==================================================
    # TRAFFIC DEMAND AND DELAY COMPARISON
    # ==================================================

    left, right = st.columns(2)

    with left:

        st.subheader("Traffic Demand")

        demand_df = pd.DataFrame({
            "Approach": APPROACH_ORDER,
            "Traffic_Volume": traffic_volume
        })

        fig_demand = px.bar(
            demand_df,
            x="Approach",
            y="Traffic_Volume",
            text_auto=".0f",
            color_discrete_sequence=[BLUE]
        )

        fig_demand.update_layout(
            xaxis_title="Traffic Approach",
            yaxis_title="Vehicles per Hour",
            showlegend=False,
            height=350,
            margin=dict(
                l=20,
                r=20,
                t=20,
                b=20
            )
        )

        fig_demand.update_traces(
            textposition="outside",
            cliponaxis=False
        )

        st.plotly_chart(
            fig_demand,
            use_container_width=True
        )

        st.metric(
            "Total Traffic Demand",
            f"{traffic_volume.sum():,.0f} veh/h"
        )

    with right:

        st.subheader("Vehicle Delay Comparison")

        method_labels = {
            "Existing Timing": "Existing",
            "Single-objective ES": "Single ES",
            "Efficiency-oriented": "Efficiency",
            "Balanced": "Balanced",
            "Fairness-oriented": "Fairness"
        }

        delay_df = comparison.copy()

        delay_df["Schedule"] = delay_df[
            "Method"
        ].map(method_labels)

        fig_delay = go.Figure()

        fig_delay.add_trace(
            go.Bar(
                name="Average Delay",
                x=delay_df["Schedule"],
                y=delay_df["Average_Delay"],
                marker_color=BLUE,
                text=delay_df[
                    "Average_Delay"
                ].round(2),
                textposition="outside"
            )
        )

        fig_delay.add_trace(
            go.Bar(
                name="Maximum Approach Delay",
                x=delay_df["Schedule"],
                y=delay_df["Maximum_Delay"],
                marker_color=ORANGE,
                text=delay_df[
                    "Maximum_Delay"
                ].round(2),
                textposition="outside"
            )
        )

        fig_delay.update_layout(
            barmode="group",
            xaxis_title="Signal Schedule",
            yaxis_title="Delay (s/veh)",
            height=350,
            legend=dict(
                orientation="h",
                y=1.15
            ),
            margin=dict(
                l=20,
                r=20,
                t=45,
                b=20
            )
        )

        fig_delay.update_traces(
            cliponaxis=False
        )

        st.plotly_chart(
            fig_delay,
            use_container_width=True
        )

    st.divider()


    # ==================================================
    # GREEN TIME COMPARISON
    # ==================================================

    st.subheader(
        "Existing and Optimized Green Times"
    )

    optimized_green = single_es[
        APPROACH_ORDER
    ].to_numpy(dtype=float)

    timing_df = pd.DataFrame({
        "Approach": APPROACH_ORDER,
        "Existing Timing": original_green,
        "Optimized Timing": optimized_green
    })

    fig_timing = go.Figure()

    fig_timing.add_trace(
        go.Bar(
            name="Existing Timing",
            x=timing_df["Approach"],
            y=timing_df["Existing Timing"],
            marker_color=GRAY,
            text=timing_df[
                "Existing Timing"
            ].round(2),
            textposition="outside"
        )
    )

    fig_timing.add_trace(
        go.Bar(
            name="Optimized Timing",
            x=timing_df["Approach"],
            y=timing_df["Optimized Timing"],
            marker_color=GREEN,
            text=timing_df[
                "Optimized Timing"
            ].round(2),
            textposition="outside"
        )
    )

    fig_timing.update_layout(
        barmode="group",
        xaxis_title="Traffic Approach",
        yaxis_title="Green Duration (seconds)",
        height=360,
        legend=dict(
            orientation="h",
            y=1.12
        ),
        margin=dict(
            l=20,
            r=20,
            t=40,
            b=20
        )
    )

    fig_timing.update_traces(
        cliponaxis=False
    )

    st.plotly_chart(
        fig_timing,
        use_container_width=True
    )


    # ==================================================
    # OPTIMIZED GREEN TIME CARDS
    # ==================================================

    approach_columns = st.columns(4)

    approach_names = {
        "NB": "Northbound",
        "SB": "Southbound",
        "WB": "Westbound",
        "EB": "Eastbound"
    }

    for i, approach in enumerate(APPROACH_ORDER):

        approach_columns[i].metric(
            approach_names[approach],
            f"{optimized_green[i]:.2f} s"
        )

    st.divider()


    # ==================================================
    # MULTI-OBJECTIVE SOLUTION SUMMARY
    # ==================================================

    st.subheader(
        "Multi-objective Solution Alternatives"
    )

    representatives = comparison[
        comparison["Method"].isin([
            "Efficiency-oriented",
            "Balanced",
            "Fairness-oriented"
        ])
    ].copy()

    representative_table = representatives[
        [
            "Method",
            "Cycle_Length",
            "Average_Delay",
            "Maximum_Delay",
            "Average_Reduction_pct",
            "Maximum_Reduction_pct"
        ]
    ].rename(columns={
        "Method": "Solution",
        "Cycle_Length": "Cycle (s)",
        "Average_Delay": "Average Delay (s/veh)",
        "Maximum_Delay": "Maximum Delay (s/veh)",
        "Average_Reduction_pct": "Average Reduction (%)",
        "Maximum_Reduction_pct": "Maximum Reduction (%)"
    })

    st.dataframe(
        representative_table.round(3),
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # DATASET AND MODEL INFORMATION
    # ==================================================

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Traffic Dataset")

        display_df = traffic_df[
            [
                "approach",
                "through_veh_h",
                "left_veh_h",
                "right_veh_h",
                "total_veh_h",
                "green_s"
            ]
        ].rename(columns={
            "approach": "Approach",
            "through_veh_h": "Through",
            "left_veh_h": "Left",
            "right_veh_h": "Right",
            "total_veh_h": "Total Demand",
            "green_s": "Existing Green"
        })

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Source: Dhahran signalized intersection "
            "traffic dataset used in the Colab experiments."
        )

    with right:

        st.subheader("Optimization Constraints")

        constraints_df = pd.DataFrame({
            "Parameter": [
                "Minimum Green",
                "Maximum Green",
                "Minimum Cycle",
                "Maximum Cycle",
                "Total Clearance Time",
                "Assumed Effective Lanes per Approach",
                "Saturation Flow per Lane",
                "Assumed Saturation Flow per Approach"
            ],
            "Value": [
                f"{MIN_GREEN} s",
                f"{MAX_GREEN} s",
                f"{MIN_CYCLE} s",
                f"{MAX_CYCLE} s",
                f"{TOTAL_CLEARANCE_TIME} s",
                f"{effective_lanes}",
                f"{SATURATION_FLOW_PER_LANE:,} veh/h",
                f"{saturation_flow:,} veh/h"
            ]
        })

        st.dataframe(
            constraints_df,
            use_container_width=True,
            hide_index=True
        )


    # ==================================================
    # MODEL ASSUMPTIONS
    # ==================================================

    with st.expander(
        "Model assumptions and limitations"
    ):

        st.markdown(
            """
            - The delay values are estimated using a
              simplified HCM model, not measured
              directly after field implementation.

            - Missing traffic movement values are
              treated as zero.

            - Saturation flow is assumed to be 1,800 veh/h per lane,
              with 2 effective lanes per approach at Intersection 1
              and 3 at Intersection 2 (3,600 and 5,400 veh/h respectively).
              The source paper does not specify lane counts.

            - Traffic demand is static within each
              evaluated scenario.

            - Each intersection is optimized
              independently using four signal phases.

            - Existing signal timings are retained
              as historical reference conditions,
              even when they violate the new
              optimization constraints.
            """
        )
