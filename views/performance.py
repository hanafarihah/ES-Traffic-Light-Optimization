import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    load_independent_runs,
    load_statistical_summary,
    load_accuracy_comparison,
    load_accuracy_runs,
    load_accuracy_summary,
    load_mo_independent_runs,
    load_mo_statistical_summary,
    load_all_pareto_solutions,
    load_sensitivity_runs,
    load_sensitivity_summary,
    load_multi_objective_comparison,
    load_tradeoff_results
)


from algorithms.traffic_model import get_saturation_flow
from algorithms.single_objective_es import SO_EVALUATION_BUDGET
from algorithms.multi_objective_es import MO_EVALUATION_BUDGET


GROUP_REFERENCE_DELAYS = {1: 57.50625, 2: 47.27080}
EXPECTED_RUNS = 30

BLUE = "#1D4ED8"
GREEN = "#16A34A"
ORANGE = "#D97706"
GRAY = "#94A3B8"


# ==================================================
# FILTER RESULTS BY INTERSECTION
# ==================================================

def filter_intersection(df, intersection):

    if df.empty:

        return pd.DataFrame()

    if "Intersection" not in df.columns:

        return pd.DataFrame()

    return df[
        df["Intersection"] == intersection
    ].copy()


# ==================================================
# INDEPENDENT RUNS
# ==================================================

def show_experiment_checks(runs, expected_evaluations):
    st.caption(f"Standard experiment: {EXPECTED_RUNS} independent runs, {expected_evaluations:,} fitness evaluations per run (including the initial population).")
    if len(runs) != EXPECTED_RUNS:
        st.warning(f"Expected {EXPECTED_RUNS} runs but found {len(runs)} in the saved data.")
    if "Fitness_Evaluations" in runs.columns:
        if not runs["Fitness_Evaluations"].eq(expected_evaluations).all():
            st.warning("Some saved runs do not match the agreed evaluation budget.")
    else:
        st.warning("The saved run data has no fitness evaluation count column.")


def render_independent_runs(intersection):

    runs = filter_intersection(
        load_independent_runs(),
        intersection
    )

    summary = filter_intersection(
        load_statistical_summary(),
        intersection
    )

    if runs.empty:

        st.info(
            "Independent-run results are not available."
        )

        return

    st.subheader("Independent ES Experiments")
    show_experiment_checks(runs, SO_EVALUATION_BUDGET)

    st.write(
        "Evaluate single-objective Evolution Strategy "
        "consistency across different random seeds."
    )

    cols = st.columns(4)

    cols[0].metric(
        "Independent Runs",
        len(runs)
    )

    cols[1].metric(
        "Mean Best Delay",
        f"{runs['Best_Delay'].mean():.4f} s/veh"
    )

    cols[2].metric(
        "Mean Execution Time",
        f"{runs['Execution_Time'].mean():.3f} s"
    )

    feasible_count = int(
        runs["Feasible"]
        .astype(str)
        .str.lower()
        .eq("true")
        .sum()
    )

    cols[3].metric(
        "Feasible Runs",
        f"{feasible_count}/{len(runs)}"
    )

    extra = st.columns(3)
    extra[0].metric("Best Delay", f"{runs['Best_Delay'].min():.6f} s/veh")
    extra[1].metric("Worst Delay", f"{runs['Best_Delay'].max():.6f} s/veh")
    extra[2].metric("Delay Std. Dev.", f"{runs['Best_Delay'].std():.3e} s/veh")

    left, right = st.columns(2)

    with left:

        fig_delay = px.box(
            runs,
            y="Best_Delay",
            points="all",
            title="Final Fitness Distribution",
            color_discrete_sequence=[BLUE]
        )

        fig_delay.update_layout(
            yaxis_title="Average Delay (s/veh)",
            height=380
        )

        st.plotly_chart(
            fig_delay,
            use_container_width=True
        )

    with right:

        fig_time = px.line(
            runs,
            x="Run",
            y="Execution_Time",
            markers=True,
            title="Execution Time Across Runs",
            color_discrete_sequence=[ORANGE]
        )

        fig_time.update_layout(
            xaxis_title="Independent Run",
            yaxis_title="Execution Time (s)",
            height=380
        )

        st.plotly_chart(
            fig_time,
            use_container_width=True
        )

    # Convergence generation distribution
    fig_convergence = px.bar(
        runs,
        x="Run",
        y="Convergence_Generation",
        title="Convergence Generation Across Runs",
        color_discrete_sequence=[GREEN]
    )

    fig_convergence.add_hline(
        y=runs["Convergence_Generation"].mean(),
        line_dash="dash",
        annotation_text="Mean Convergence"
    )

    fig_convergence.update_layout(
        xaxis_title="Independent Run",
        yaxis_title="Convergence Generation",
        height=350
    )

    st.plotly_chart(
        fig_convergence,
        use_container_width=True
    )

    st.caption(
        "Convergence is defined as reaching within "
        "1% of the final best fitness."
    )

    if not summary.empty:

        st.markdown("### Statistical Summary")

        st.dataframe(
            summary.round(6),
            hide_index=True,
            use_container_width=True
        )

    with st.expander("View All Independent Runs"):

        st.dataframe(
            runs.round(6),
            hide_index=True,
            use_container_width=True
        )


# ==================================================
# NUMERICAL ACCURACY ANALYSIS
# ==================================================

def render_accuracy(intersection):

    comparison = filter_intersection(
        load_accuracy_comparison(),
        intersection
    )

    runs = filter_intersection(
        load_accuracy_runs(),
        intersection
    )

    summary = filter_intersection(
        load_accuracy_summary(),
        intersection
    )

    if comparison.empty or runs.empty:

        st.info(
            "Numerical accuracy assessment files "
            "are not available."
        )

        return

    st.subheader(
        "Numerical Reference and Solution Accuracy"
    )

    st.write(
        "Compare the ES solutions against the "
        "common group numerical reference, checked using "
        "multi-start SLSQP under the same traffic model."
    )

    result = comparison.iloc[0]
    group_reference = GROUP_REFERENCE_DELAYS[intersection]
    st.caption(f"Agreed group reference: {group_reference:.5f} s/veh.")
    if not np.isclose(result["Reference_Delay"], group_reference, rtol=0, atol=1e-8):
        st.warning("The saved reference differs from the common group benchmark. Verify the updated accuracy CSV files before comparing algorithms.")

    cols = st.columns(4)

    cols[0].metric(
        "ES Delay",
        f"{result['ES_Delay']:.8f}"
    )

    cols[1].metric(
        "Reference Delay",
        f"{result['Reference_Delay']:.8f}"
    )

    cols[2].metric(
        "Mean Reference Gap",
        f"{runs['Reference_Gap_pct'].mean():.8f}%"
    )

    cols[3].metric(
        "Mean Absolute Difference",
        f"{runs['Absolute_Difference'].mean():.8f}"
    )

    fig_accuracy = px.line(
        runs,
        x="Run",
        y="Reference_Gap_pct",
        markers=True,
        title="Relative Reference Gap Across Runs",
        color_discrete_sequence=[BLUE]
    )

    fig_accuracy.add_hline(
        y=0,
        line_dash="dash",
        line_color="black",
        annotation_text="Numerical Reference"
    )

    fig_accuracy.update_layout(
        xaxis_title="Independent Run",
        yaxis_title="Relative Reference Gap (%)",
        height=400
    )

    fig_accuracy.update_yaxes(
        tickformat=".1e"
    )

    st.plotly_chart(
        fig_accuracy,
        use_container_width=True
    )

    st.markdown("### Reference Comparison")

    st.dataframe(
        comparison.round(8),
        hide_index=True,
        use_container_width=True
    )

    if not summary.empty:

        st.markdown("### Accuracy Statistics")

        st.dataframe(
            summary.round(8),
            hide_index=True,
            use_container_width=True
        )

    st.info(
        "A reference gap close to zero indicates "
        "close numerical agreement with SLSQP. "
        "It does not establish guaranteed global "
        "optimality or real-world prediction accuracy."
    )


# ==================================================
# MULTI-OBJECTIVE PERFORMANCE
# ==================================================

def render_multi_objective_quality(intersection):

    runs = filter_intersection(
        load_mo_independent_runs(),
        intersection
    )

    summary = filter_intersection(
        load_mo_statistical_summary(),
        intersection
    )

    fronts = filter_intersection(
        load_all_pareto_solutions(),
        intersection
    )

    if runs.empty:

        st.info(
            "Multi-objective statistical results "
            "are not available."
        )

        return

    st.subheader("Multi-objective Solution Quality")
    show_experiment_checks(runs, MO_EVALUATION_BUDGET)

    cols = st.columns(4)

    cols[0].metric(
        "Independent Runs",
        len(runs)
    )

    cols[1].metric(
        "Mean Hypervolume",
        f"{runs['Hypervolume'].mean():.6f}"
    )

    cols[2].metric(
        "Hypervolume Std. Dev.",
        f"{runs['Hypervolume'].std():.6f}"
    )

    cols[3].metric(
        "Mean Unique Pareto Points",
        f"{runs['Unique_Pareto_Points'].mean():.2f}"
    )

    if {"Min_Average_Delay", "Min_Maximum_Delay"}.issubset(runs.columns):
        avg_col, max_col = st.columns(2)
        avg_col.metric("Lowest Average Delay Across Runs", f"{runs['Min_Average_Delay'].min():.5f} s/veh")
        max_col.metric("Lowest Maximum Delay Across Runs", f"{runs['Min_Maximum_Delay'].min():.5f} s/veh")
        st.caption("These objective minima may be attained by different schedules.")

    left, right = st.columns(2)

    with left:

        fig_hv = px.line(
            runs,
            x="Run",
            y="Hypervolume",
            markers=True,
            title="Hypervolume Consistency",
            color_discrete_sequence=[BLUE]
        )

        fig_hv.add_hline(
            y=runs["Hypervolume"].mean(),
            line_dash="dash",
            annotation_text="Mean Hypervolume"
        )

        fig_hv.update_layout(
            xaxis_title="Independent Run",
            yaxis_title="Normalized Hypervolume",
            height=380
        )

        st.plotly_chart(
            fig_hv,
            use_container_width=True
        )

    with right:

        fig_size = px.bar(
            runs,
            x="Run",
            y="Unique_Pareto_Points",
            title="Unique Pareto Solutions per Run",
            color_discrete_sequence=[GREEN]
        )

        fig_size.update_layout(
            xaxis_title="Independent Run",
            yaxis_title="Unique Pareto Solutions",
            height=380
        )

        st.plotly_chart(
            fig_size,
            use_container_width=True
        )

    if not fronts.empty:

        fig_front = px.scatter(
            fronts,
            x="Average_Delay",
            y="Maximum_Delay",
            color="Run",
            hover_data=[
                "Seed",
                "NB",
                "SB",
                "WB",
                "EB",
                "Cycle_Length"
            ],
            title="Pareto Solutions Across Independent Runs",
            color_continuous_scale="Viridis",
            opacity=0.6
        )

        fig_front.update_layout(
            xaxis_title="Average Vehicle Delay (s/veh)",
            yaxis_title="Maximum Approach Delay (s/veh)",
            height=450
        )

        st.plotly_chart(
            fig_front,
            use_container_width=True
        )

    if not summary.empty:

        st.markdown(
            "### Multi-objective Statistical Summary"
        )

        st.dataframe(
            summary.round(6),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Hypervolume measures the dominated area "
        "relative to a fixed baseline-normalized "
        "reference point (1, 1). Both objectives are divided by their "
        "existing-timing delay values. Compare values using the same "
        "intersection and reference."


    )


# ==================================================
# SATURATION FLOW SENSITIVITY
# ==================================================

def render_sensitivity(intersection):

    summary = filter_intersection(
        load_sensitivity_summary(),
        intersection
    )

    runs = filter_intersection(
        load_sensitivity_runs(),
        intersection
    )

    if summary.empty:

        st.info(
            "Saturation flow sensitivity results "
            "are not available."
        )

        return

    summary = summary.sort_values(
        "Saturation_Flow"
    )

    st.subheader(
        "Saturation Flow Sensitivity Analysis"
    )

    st.write(
        "Evaluate the effect of different assumed "
        "traffic capacity levels on the existing "
        "schedule, fixed ES schedule and "
        "reoptimized ES schedule."
    )

    nominal_flow = get_saturation_flow(intersection)
    st.caption(f"Nominal group setting for this intersection: {nominal_flow:,} veh/h per approach. Other capacities are sensitivity scenarios.")

    fig_sensitivity = go.Figure()

    for column, label, color in [
        (
            "Baseline_Delay",
            "Existing Schedule",
            GRAY
        ),
        (
            "Nominal_ES_Delay",
            "Fixed ES Schedule",
            ORANGE
        ),
        (
            "Mean_Reoptimized_Delay",
            "Reoptimized ES",
            BLUE
        )
    ]:

        fig_sensitivity.add_trace(
            go.Scatter(
                x=summary["Saturation_Flow"],
                y=summary[column],
                mode="lines+markers",
                name=label,
                line=dict(color=color)
            )
        )

    fig_sensitivity.update_layout(
        xaxis_title="Assumed Saturation Flow (veh/h)",
        yaxis_title="Average Vehicle Delay (s/veh)",
        height=420
    )

    st.plotly_chart(
        fig_sensitivity,
        use_container_width=True
    )

    scenario = st.selectbox(
        "Explore Capacity Scenario",
        summary["Scenario"].tolist(),
        index=next((i for i, flow in enumerate(summary["Saturation_Flow"]) if flow == nominal_flow), 0),
        key=f"sensitivity_scenario_{intersection}"
    )

    selected = summary[
        summary["Scenario"] == scenario
    ].iloc[0]

    cols = st.columns(4)

    cols[0].metric(
        "Saturation Flow",
        f"{selected['Saturation_Flow']:,.0f}"
    )

    cols[1].metric(
        "Existing Delay",
        f"{selected['Baseline_Delay']:.2f}"
    )

    cols[2].metric(
        "Reoptimized Delay",
        f"{selected['Mean_Reoptimized_Delay']:.2f}"
    )

    cols[3].metric(
        "Delay Reduction",
        f"{selected['Mean_Reduction_pct']:.2f}%"
    )

    max_saturation = selected[
        "Mean_Max_Saturation"
    ]

    if max_saturation > 1:

        st.warning(
            f"Mean maximum degree of saturation "
            f"is {max_saturation:.3f}. "
            "The current traffic demand exceeds "
            "the modeled capacity of at least "
            "one approach on average."
        )

    else:

        st.success(
            f"Mean maximum degree of saturation "
            f"is {max_saturation:.3f}, below or "
            "equal to the saturation threshold."
        )

    fig_saturation = px.bar(
        summary,
        x="Scenario",
        y="Mean_Max_Saturation",
        title="Degree of Saturation by Scenario",
        color_discrete_sequence=[ORANGE]
    )

    fig_saturation.add_hline(
        y=1.0,
        line_dash="dash",
        annotation_text="Saturation Threshold"
    )

    fig_saturation.update_layout(
        height=330
    )

    st.plotly_chart(
        fig_saturation,
        use_container_width=True
    )

    st.dataframe(
        summary.round(4),
        use_container_width=True,
        hide_index=True
    )

    if not runs.empty:

        with st.expander(
            "View Sensitivity Experiment Records"
        ):

            st.dataframe(
                runs.round(4),
                use_container_width=True,
                hide_index=True
            )


# ==================================================
# EXISTING VS SINGLE VS MULTI-OBJECTIVE ES
# ==================================================

def render_comparison(intersection):

    comparison = filter_intersection(
        load_multi_objective_comparison(),
        intersection
    )

    tradeoff = filter_intersection(
        load_tradeoff_results(),
        intersection
    )

    if comparison.empty:

        st.info(
            "Comparative results are not available."
        )

        return

    st.subheader(
        "Single-objective and Multi-objective Comparison"
    )

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            name="Average Delay",

            x=comparison["Method"],

            y=comparison["Average_Delay"],

            marker_color=BLUE
        )
    )

    fig.add_trace(
        go.Bar(
            name="Maximum Approach Delay",

            x=comparison["Method"],

            y=comparison["Maximum_Delay"],

            marker_color=ORANGE
        )
    )

    fig.update_layout(
        barmode="group",
        xaxis_title="Traffic Signal Schedule",
        yaxis_title="Vehicle Delay (s/veh)",
        height=420
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        comparison.round(4),
        use_container_width=True,
        hide_index=True
    )

    if not tradeoff.empty:

        st.markdown(
            "### Efficiency–Fairness Trade-off"
        )

        fig_tradeoff = go.Figure()

        fig_tradeoff.add_trace(
            go.Bar(
                name="Average Delay Increase (%)",

                x=tradeoff["Solution_Type"],

                y=tradeoff[
                    "Average_Delay_Increase_pct"
                ],

                marker_color=ORANGE
            )
        )

        fig_tradeoff.add_trace(
            go.Bar(
                name="Maximum Delay Reduction (%)",

                x=tradeoff["Solution_Type"],

                y=tradeoff[
                    "Maximum_Delay_Reduction_pct"
                ],

                marker_color=GREEN
            )
        )

        fig_tradeoff.update_layout(
            barmode="group",
            yaxis_title="Percentage (%)",
            height=380
        )

        st.plotly_chart(
            fig_tradeoff,
            use_container_width=True
        )

        st.dataframe(
            tradeoff.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "Trade-off percentages are relative to "
            "the efficiency-oriented Pareto solution."
        )

    st.download_button(
        "Download Comparison Results",

        comparison.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"ES_comparison_intersection_"
            f"{intersection}.csv"
        ),

        mime="text/csv"
    )


# ==================================================
# PERFORMANCE ANALYSIS PAGE
# ==================================================

def render(intersection):

    st.subheader(
        f"Performance Analysis — Intersection {intersection}"
    )

    st.write(
        "Explore the statistical reliability, "
        "numerical accuracy, Pareto front quality "
        "and sensitivity of Evolution Strategy."
    )

    st.caption(
        "This page presents the precomputed "
        "experimental results from Google Colab."
    )

    tabs = st.tabs([
        "Independent Runs",
        "Solution Accuracy",
        "Multi-objective Quality",
        "Sensitivity Analysis",
        "Comparison"
    ])

    with tabs[0]:

        render_independent_runs(intersection)

    with tabs[1]:

        render_accuracy(intersection)

    with tabs[2]:

        render_multi_objective_quality(intersection)

    with tabs[3]:

        render_sensitivity(intersection)

    with tabs[4]:

        render_comparison(intersection)
