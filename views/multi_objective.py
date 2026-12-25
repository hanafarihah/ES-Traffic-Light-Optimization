import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    get_intersection_data,
    load_pareto_front,
    load_convergence
)

from algorithms.multi_objective_es import (
    MO_MU,
    MO_LAMBDA,
    MO_MAX_GENERATIONS,
    MO_EVALUATION_BUDGET,
    multi_objective_evolution_strategy,
    create_pareto_dataframe,
    select_representative_solutions,
    calculate_normalized_hypervolume
)

from algorithms.single_objective_es import INITIAL_SIGMA, RANDOM_SEED

from algorithms.traffic_model import (
    APPROACH_ORDER,
    get_saturation_flow,
    calculate_hcm_delay,
    calculate_cycle_length,
    calculate_improvement,
    is_feasible
)


BLUE = "#1D4ED8"
GREEN = "#16A34A"
ORANGE = "#D97706"
GRAY = "#94A3B8"


# ==================================================
# MULTI-OBJECTIVE DASHBOARD
# ==================================================

def render(intersection):

    st.subheader(
        "Multi-objective Evolution Strategy"
    )

    st.write(
        "Simultaneously minimize average vehicle "
        "delay and maximum approach delay to "
        "explore traffic efficiency and "
        "worst-approach delay trade-offs."
    )

    (
        traffic_df,
        default_traffic,
        original_green
    ) = get_intersection_data(intersection)

    nominal_saturation_flow = get_saturation_flow(intersection)

    mode = st.radio(
        "Optimization Mode",
        [
            "Precomputed Results",
            "Live Optimization"
        ],
        horizontal=True,
        key="multi_mode"
    )


    # ==================================================
    # PRECOMPUTED RESULTS
    # ==================================================

    if mode == "Precomputed Results":

        pareto_df = load_pareto_front(
            intersection
        ).copy()

        history = load_convergence(
            intersection,
            mode="multi"
        )

        traffic_volume = default_traffic.copy()

        saturation_flow = nominal_saturation_flow

        evaluations = int(
            history["Evaluations"].iloc[-1]
        )

        run_parameters = {
            "Parent Population": MO_MU,
            "Offspring Population": MO_LAMBDA,
            "Generations": MO_MAX_GENERATIONS,
            "Initial Sigma": INITIAL_SIGMA,
            "Random Seed": RANDOM_SEED,
            "Saturation Flow": saturation_flow
        }

        execution_time = None

        run_token = "precomputed"

        if evaluations != MO_EVALUATION_BUDGET:
            st.warning("Saved evaluation count differs from the finalized experimental budget. Check the uploaded CSV files.")

        st.info(
            "Displaying the original multi-objective "
            "ES results from Google Colab."
        )


    # ==================================================
    # LIVE OPTIMIZATION
    # ==================================================

    else:

        st.markdown("### Algorithm Parameters")
        st.caption(
            "Defaults match the finalized group experiment. Changing the settings or demand "
            "creates an exploratory scenario, not a controlled group comparison."
        )

        session_key = (
            f"multi_live_result_final_{intersection}"
        )

        with st.form(
            key=f"multi_es_form_final_{intersection}"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                mu = st.slider(
                    "Parent Population (μ)",
                    min_value=5,
                    max_value=50,
                    value=MO_MU,
                    step=5
                )

                initial_sigma = st.slider(
                    "Initial Mutation Step Size (σ)",
                    min_value=0.1,
                    max_value=20.0,
                    value=INITIAL_SIGMA,
                    step=0.1
                )

            with col2:

                lambda_ = st.slider(
                    "Offspring Population (λ)",
                    min_value=20,
                    max_value=200,
                    value=MO_LAMBDA,
                    step=10
                )

                seed = st.number_input(
                    "Random Seed",
                    min_value=0,
                    max_value=999999,
                    value=RANDOM_SEED,
                    step=1
                )

            with col3:

                generations = st.slider(
                    "Maximum Generations",
                    min_value=20,
                    max_value=500,
                    value=MO_MAX_GENERATIONS,
                    step=10
                )

                saturation_flow = st.number_input(
                    "Saturation Flow (veh/h)",
                    min_value=1800,
                    max_value=9000,
                    value=int(nominal_saturation_flow),
                    step=100,
                    key=f"multi_saturation_final_{intersection}"
                )

            # Customize traffic demand
            st.markdown("### Traffic Demand")

            demand_columns = st.columns(4)

            traffic_volume = []

            for i, approach in enumerate(
                APPROACH_ORDER
            ):

                value = demand_columns[i].number_input(
                    f"{approach} (veh/h)",
                    min_value=0.0,
                    max_value=20000.0,
                    value=float(default_traffic[i]),
                    step=10.0,
                    key=(
                        f"multi_traffic_"
                        f"{intersection}_{approach}"
                    )
                )

                traffic_volume.append(value)

            traffic_volume = np.asarray(
                traffic_volume,
                dtype=float
            )

            st.caption(f"Fitness evaluations for the last submitted or default form settings: {mu + lambda_ * generations:,}")

            submitted = st.form_submit_button(
                "Run Multi-objective ES",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if np.sum(traffic_volume) <= 0:

                st.error(
                    "Total traffic demand must "
                    "be greater than zero."
                )

            else:

                try:

                    with st.spinner(
                        "Generating optimized "
                        "Pareto solutions..."
                    ):

                        result = (
                            multi_objective_evolution_strategy(
                                traffic_volume=traffic_volume,
                                mu=mu,
                                lambda_=lambda_,
                                max_generations=generations,
                                seed=int(seed),
                                saturation_flow=saturation_flow,
                                initial_sigma=initial_sigma
                            )
                        )

                    # Assign a new identifier to each run
                    previous = st.session_state.get(
                        session_key,
                        {}
                    )

                    run_number = (
                        previous.get("run_number", 0) + 1
                    )

                    st.session_state[session_key] = {
                        "result": result,

                        "traffic_volume": (
                            traffic_volume.copy()
                        ),

                        "saturation_flow": (
                            saturation_flow
                        ),

                        "run_number": run_number,
                        "parameters": {
                            "Parent Population": mu,
                            "Offspring Population": lambda_,
                            "Generations": generations,
                            "Initial Sigma": initial_sigma,
                            "Random Seed": int(seed),
                            "Saturation Flow": saturation_flow
                        }
                    }

                    st.success(
                        "Multi-objective optimization "
                        "completed successfully."
                    )

                except ValueError as error:

                    st.error(str(error))

        if session_key not in st.session_state:

            st.info(
                "Configure the parameters and click "
                "Run Multi-objective ES."
            )

            return

        saved = st.session_state[session_key]

        run_parameters = saved["parameters"]
        result = saved["result"]

        traffic_volume = saved["traffic_volume"]

        saturation_flow = saved["saturation_flow"]

        pareto_df = create_pareto_dataframe(
            result
        )

        history = result["history"]

        evaluations = result["evaluations"]
        if (
            run_parameters["Parent Population"] != MO_MU
            or run_parameters["Offspring Population"] != MO_LAMBDA
            or run_parameters["Generations"] != MO_MAX_GENERATIONS
            or saturation_flow != nominal_saturation_flow
            or not np.array_equal(traffic_volume, default_traffic)
        ):
            st.caption("Exploratory result: not directly comparable with the standard group experiment.")

        execution_time = result["execution_time"]

        run_token = (
            f"live_{saved['run_number']}"
        )


    # ==================================================
    # PREPARE PARETO DATA
    # ==================================================

    pareto_df = pareto_df.drop_duplicates(
        subset=[
            "Average_Delay",
            "Maximum_Delay"
        ]
    )

    pareto_df = pareto_df.sort_values(
        "Average_Delay"
    ).reset_index(drop=True)

    pareto_df["Solution_ID"] = np.arange(
        1,
        len(pareto_df) + 1
    )

    baseline_delays = calculate_hcm_delay(
        original_green,
        traffic_volume,
        saturation_flow
    )

    baseline_average = np.average(
        baseline_delays,
        weights=traffic_volume
    )

    baseline_maximum = np.max(
        baseline_delays
    )

    hypervolume = calculate_normalized_hypervolume(
        pareto_df[["Average_Delay", "Maximum_Delay"]].to_numpy(),
        baseline_average,
        baseline_maximum
    )


    # ==================================================
    # PERFORMANCE INDICATORS
    # ==================================================

    st.divider()

    st.markdown("### Pareto Front Performance")

    cols = st.columns(4)

    cols[0].metric(
        "Unique Pareto Solutions",
        len(pareto_df)
    )

    cols[1].metric(
        "Minimum Average Delay",
        f"{pareto_df['Average_Delay'].min():.3f} s/veh"
    )

    cols[2].metric(
        "Minimum Maximum Delay",
        f"{pareto_df['Maximum_Delay'].min():.3f} s/veh"
    )

    cols[3].metric(
        "Normalized Hypervolume",
        f"{hypervolume:.6f}"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Fitness Evaluations",
        f"{evaluations:,}"
    )

    if execution_time is not None:

        col2.metric(
            "Execution Time",
            f"{execution_time:.3f} s"
        )

    st.caption(
        "The minimum values of the two objectives "
        "may belong to different schedules. "
        "Hypervolume is normalized using the "
        "existing-condition objective values."
    )


    # ==================================================
    # OBJECTIVE PREFERENCE
    # ==================================================

    with st.expander("Optimization Configuration"):
        st.dataframe(
            pd.DataFrame({
                "Parameter": list(run_parameters),
                "Value": list(run_parameters.values())
            }),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    st.markdown(
        "### Efficiency–Fairness Preference"
    )

    efficiency_weight = st.slider(
        "Importance of Average Vehicle Delay (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=5,
        key=(
            f"mo_preference_"
            f"{intersection}_{run_token}"
        )
    )

    fairness_weight = (
        100 - efficiency_weight
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Efficiency Preference",
        f"{efficiency_weight}%"
    )

    col2.metric(
        "Fairness Preference",
        f"{fairness_weight}%"
    )

    representatives = (
        select_representative_solutions(
            pareto_df,
            efficiency_weight=(
                efficiency_weight / 100
            )
        )
    )

    st.caption(
        "Preference changes select a different "
        "solution from the existing Pareto front. "
        "They do not rerun or alter the "
        "multi-objective ES algorithm."
    )


    # ==================================================
    # INTERACTIVE PARETO FRONT
    # ==================================================

    st.markdown("### Interactive Pareto Front")

    solution_colors = {
        "Efficiency-oriented": BLUE,
        "Balanced": GREEN,
        "Fairness-oriented": ORANGE
    }

    fig_pareto = go.Figure()

    # Connect Pareto points
    fig_pareto.add_trace(
        go.Scatter(
            x=pareto_df["Average_Delay"],
            y=pareto_df["Maximum_Delay"],
            mode="lines+markers",
            name="Pareto Solutions",
            line=dict(
                color=GRAY,
                dash="dash"
            ),
            marker=dict(
                color=GRAY,
                size=8
            ),
            customdata=pareto_df[
                ["Solution_ID", "Cycle_Length"]
            ].to_numpy(),
            hovertemplate=(
                "Solution %{customdata[0]:.0f}"
                "<br>Average delay: %{x:.4f}"
                "<br>Maximum delay: %{y:.4f}"
                "<br>Cycle: %{customdata[1]:.2f}s"
                "<extra></extra>"
            )
        )
    )

    # Highlight representative solutions
    for _, row in representatives.iterrows():

        solution_type = row["Solution_Type"]

        fig_pareto.add_trace(
            go.Scatter(
                x=[row["Average_Delay"]],
                y=[row["Maximum_Delay"]],
                mode="markers",
                name=solution_type,
                marker=dict(
                    color=solution_colors[
                        solution_type
                    ],
                    size=15,
                    line=dict(
                        width=1,
                        color="#FFFFFF"
                    )
                ),
                customdata=[[
                    row["Solution_ID"],
                    row["Cycle_Length"]
                ]],
                hovertemplate=(
                    "Solution %{customdata[0]:.0f}"
                    "<br>Average delay: %{x:.4f}"
                    "<br>Maximum delay: %{y:.4f}"
                    "<extra></extra>"
                )
            )
        )

    fig_pareto.update_layout(
        xaxis_title=(
            "Average Vehicle Delay (s/veh)"
        ),
        yaxis_title=(
            "Maximum Approach Delay (s/veh)"
        ),
        height=480,
        clickmode="event+select",
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    selection_method = st.radio(
        "Solution Selection Method",
        [
            "Preference-based Solution",
            "Select from Pareto Front"
        ],
        horizontal=True
    )

    event = st.plotly_chart(
        fig_pareto,
        use_container_width=True,
        on_select="rerun",
        selection_mode="points",
        key=(
            f"pareto_chart_"
            f"{intersection}_{run_token}"
        )
    )


    # ==================================================
    # SELECT INDIVIDUAL PARETO SOLUTION
    # ==================================================

    if selection_method == (
        "Preference-based Solution"
    ):

        selected = representatives.iloc[1]

    else:

        # Dropdown fallback for chart selection
        solution_id = st.selectbox(
            "Select Pareto Solution",
            options=pareto_df[
                "Solution_ID"
            ].tolist(),
            format_func=lambda x: f"Solution {x}",
            key=(
                f"pareto_solution_"
                f"{intersection}_{run_token}"
            )
        )

        # Read selected point from chart
        selected_points = event.selection.points

        if len(selected_points) > 0:

            customdata = selected_points[-1].get(
                "customdata"
            )

            if customdata is not None:

                clicked_id = int(customdata[0])

                if clicked_id in pareto_df[
                    "Solution_ID"
                ].values:

                    solution_id = clicked_id

        selected = pareto_df[
            pareto_df["Solution_ID"] == solution_id
        ].iloc[0]

        st.caption(
            "A selected chart point takes priority "
            "over the dropdown. Clear the chart "
            "selection to use the dropdown."
        )


    # ==================================================
    # SELECTED SOLUTION DETAILS
    # ==================================================

    selected_green = selected[
        APPROACH_ORDER
    ].to_numpy(dtype=float)

    selected_delays = calculate_hcm_delay(
        selected_green,
        traffic_volume,
        saturation_flow
    )

    selected_average = np.average(
        selected_delays,
        weights=traffic_volume
    )

    selected_maximum = np.max(
        selected_delays
    )

    average_reduction = calculate_improvement(
        baseline_average,
        selected_average
    )

    maximum_reduction = calculate_improvement(
        baseline_maximum,
        selected_maximum
    )

    st.divider()

    st.markdown("### Selected Traffic Schedule")

    st.caption(
        f"Pareto solution {int(selected['Solution_ID'])}"
    )

    cols = st.columns(4)

    cols[0].metric(
        "Average Delay",
        f"{selected_average:.3f} s/veh"
    )

    cols[1].metric(
        "Maximum Approach Delay",
        f"{selected_maximum:.3f} s/veh"
    )

    cols[2].metric(
        "Average Delay Reduction",
        f"{average_reduction:.2f}%"
    )

    cols[3].metric(
        "Maximum Delay Reduction",
        f"{maximum_reduction:.2f}%"
    )

    cols = st.columns(4)

    for i, approach in enumerate(
        APPROACH_ORDER
    ):

        cols[i].metric(
            f"{approach} Green Time",
            f"{selected_green[i]:.2f}s"
        )

    st.metric(
        "Selected Cycle Length",
        f"{calculate_cycle_length(selected_green):.2f}s"
    )

    if is_feasible(selected_green):

        st.success(
            "Selected schedule satisfies "
            "all signal timing constraints."
        )

    else:

        st.error(
            "Selected schedule violates "
            "signal timing constraints."
        )


    # ==================================================
    # SELECTED SCHEDULE COMPARISON
    # ==================================================

    left, right = st.columns(2)

    with left:

        st.markdown("### Green Time Comparison")

        fig_timing = go.Figure()

        fig_timing.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=original_green,
                name="Existing",
                marker_color=GRAY
            )
        )

        fig_timing.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=selected_green,
                name="Selected Pareto Solution",
                marker_color=GREEN
            )
        )

        fig_timing.update_layout(
            barmode="group",
            yaxis_title="Green Duration (s)",
            height=340
        )

        st.plotly_chart(
            fig_timing,
            use_container_width=True
        )

    with right:

        st.markdown("### Approach Delay Comparison")

        fig_delay = go.Figure()

        fig_delay.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=baseline_delays,
                name="Existing",
                marker_color=GRAY
            )
        )

        fig_delay.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=selected_delays,
                name="Selected Pareto Solution",
                marker_color=BLUE
            )
        )

        fig_delay.update_layout(
            barmode="group",
            yaxis_title="Delay (s/veh)",
            height=340
        )

        st.plotly_chart(
            fig_delay,
            use_container_width=True
        )


    # ==================================================
    # REPRESENTATIVE SOLUTIONS
    # ==================================================

    st.divider()

    st.markdown("### Representative Solutions")

    st.dataframe(
        representatives.drop(
            columns=["Solution_ID"],
            errors="ignore"
        ).round(4),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Efficiency-oriented minimizes average delay. "
        "Fairness-oriented minimizes maximum approach "
        "delay. The balanced solution follows the "
        "selected objective preference."
    )


    # ==================================================
    # MULTI-OBJECTIVE CONVERGENCE
    # ==================================================

    st.markdown(
        "### Multi-objective Convergence Analysis"
    )

    left, right = st.columns(2)

    with left:

        fig_average = go.Figure()

        fig_average.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Best_Average_Delay"],
                mode="lines",
                name="Best Average Delay",
                line=dict(color=BLUE)
            )
        )

        fig_average.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Mean_Average_Delay"],
                mode="lines",
                name="Mean Average Delay",
                line=dict(
                    color=GRAY,
                    dash="dash"
                )
            )
        )

        fig_average.update_layout(
            title="Objective 1",
            xaxis_title="Generation",
            yaxis_title="Average Delay (s/veh)",
            height=350
        )

        st.plotly_chart(
            fig_average,
            use_container_width=True
        )

    with right:

        fig_maximum = go.Figure()

        fig_maximum.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Best_Maximum_Delay"],
                mode="lines",
                name="Best Maximum Delay",
                line=dict(color=ORANGE)
            )
        )

        fig_maximum.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Mean_Maximum_Delay"],
                mode="lines",
                name="Mean Maximum Delay",
                line=dict(
                    color=GRAY,
                    dash="dash"
                )
            )
        )

        fig_maximum.update_layout(
            title="Objective 2",
            xaxis_title="Generation",
            yaxis_title="Maximum Approach Delay (s/veh)",
            height=350
        )

        st.plotly_chart(
            fig_maximum,
            use_container_width=True
        )

    st.caption(
        "The best values of both objectives "
        "are tracked independently and may "
        "belong to different individuals."
    )


    # ==================================================
    # PARETO FRONT SIZE AND SELF-ADAPTATION
    # ==================================================

    left, right = st.columns(2)

    with left:

        fig_size = go.Figure()

        fig_size.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Pareto_Front_Size"],
                mode="lines",
                line=dict(color=BLUE)
            )
        )

        fig_size.update_layout(
            title="Pareto Front Size",
            xaxis_title="Generation",
            yaxis_title="Non-dominated Individuals",
            height=320
        )

        st.plotly_chart(
            fig_size,
            use_container_width=True
        )

    with right:

        fig_sigma = go.Figure()

        fig_sigma.add_trace(
            go.Scatter(
                x=history["Generation"],
                y=history["Mean_Sigma"],
                mode="lines",
                line=dict(color=GREEN)
            )
        )

        fig_sigma.update_layout(
            title="Mutation Step Size Adaptation",
            xaxis_title="Generation",
            yaxis_title="Mean Sigma",
            height=320
        )

        st.plotly_chart(
            fig_sigma,
            use_container_width=True
        )


    # ==================================================
    # ALL PARETO SOLUTIONS
    # ==================================================

    st.divider()

    st.markdown("### All Pareto Solutions")

    st.dataframe(
        pareto_df.round(4),
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # DOWNLOAD RESULTS
    # ==================================================

    col1, col2 = st.columns(2)

    col1.download_button(
        "Download Pareto Solutions",

        data=pareto_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"ES_pareto_intersection_"
            f"{intersection}.csv"
        ),

        mime="text/csv"
    )

    col2.download_button(
        "Download Representative Solutions",

        data=representatives.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"ES_representatives_intersection_"
            f"{intersection}.csv"
        ),

        mime="text/csv"
    )
