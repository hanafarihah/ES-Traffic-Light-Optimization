import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.data_loader import (
    get_intersection_data,
    load_single_objective_results,
    load_multi_objective_comparison,
    load_convergence
)

from algorithms.single_objective_es import (
    MU,
    LAMBDA,
    MAX_GENERATIONS,
    INITIAL_SIGMA,
    RANDOM_SEED,
    SO_EVALUATION_BUDGET,
    evolution_strategy,
    convergence_generation
)

from algorithms.traffic_model import (
    get_saturation_flow,
    APPROACH_ORDER,
    calculate_hcm_delay,
    calculate_average_delay,
    calculate_cycle_length,
    calculate_improvement,
    calculate_degree_of_saturation,
    is_feasible
)


BLUE = "#1D4ED8"
GREEN = "#16A34A"
ORANGE = "#D97706"
GRAY = "#94A3B8"


# ==================================================
# SINGLE-OBJECTIVE ES PAGE
# ==================================================

def render(intersection):

    st.subheader(
        "Single-objective Evolution Strategy"
    )

    st.write(
        "Minimize traffic-volume-weighted average "
        "vehicle delay while satisfying green time "
        "and cycle length constraints."
    )

    # Load selected intersection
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
        key="single_mode"
    )

    # ==================================================
    # PRECOMPUTED RESULTS
    # ==================================================

    if mode == "Precomputed Results":

        comparison = (
            load_multi_objective_comparison()
        )

        row = comparison[
            (comparison["Intersection"] == intersection)
            & (
                comparison["Method"]
                == "Single-objective ES"
            )
        ].iloc[0]

        result_df = load_single_objective_results()

        stored_result = result_df[
            result_df["Intersection"] == intersection
        ].iloc[0]

        optimized_green = row[
            APPROACH_ORDER
        ].to_numpy(dtype=float)

        traffic_volume = default_traffic.copy()

        saturation_flow = nominal_saturation_flow

        history = load_convergence(
            intersection,
            mode="single"
        )

        execution_time = float(
            stored_result["Execution_Time_s"]
        )

        evaluations = int(
            stored_result["Fitness_Evaluations"]
        )

        run_parameters = {
            "Parent Population": MU,
            "Offspring Population": LAMBDA,
            "Generations": MAX_GENERATIONS,
            "Initial Sigma": INITIAL_SIGMA,
            "Random Seed": RANDOM_SEED,
            "Saturation Flow": saturation_flow
        }

        if evaluations != SO_EVALUATION_BUDGET:
            st.warning("Saved evaluation count differs from the finalized experimental budget. Check the uploaded CSV files.")

        st.info(
            "Displaying the original Google Colab "
            "experimental results."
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
            f"single_live_result_final_{intersection}"
        )

        with st.form(
            key=f"single_es_form_final_{intersection}"
        ):

            col1, col2, col3 = st.columns(3)

            with col1:

                mu = st.slider(
                    "Parent Population (μ)",
                    min_value=5,
                    max_value=50,
                    value=MU,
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
                    value=LAMBDA,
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
                    value=MAX_GENERATIONS,
                    step=10
                )

                saturation_flow = st.number_input(
                    "Saturation Flow (veh/h)",
                    min_value=1800,
                    max_value=9000,
                    value=int(nominal_saturation_flow),
                    step=100,
                    key=f"single_saturation_final_{intersection}"
                )

            # Traffic demand customization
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
                        f"single_traffic_"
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
                "Run Evolution Strategy",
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
                        "Optimizing traffic signal "
                        "green durations..."
                    ):

                        result = evolution_strategy(
                            traffic_volume=traffic_volume,
                            mu=mu,
                            lambda_=lambda_,
                            max_generations=generations,
                            seed=int(seed),
                            saturation_flow=saturation_flow,
                            initial_sigma=initial_sigma
                        )

                    # Store result and submitted parameters
                    st.session_state[session_key] = {
                        "result": result,

                        "traffic_volume": (
                            traffic_volume.copy()
                        ),

                        "saturation_flow": (
                            saturation_flow
                        ),

                        "parameters": {
                            "Parent Population": mu,

                            "Offspring Population": (
                                lambda_
                            ),

                            "Generations": generations,

                            "Initial Sigma": (
                                initial_sigma
                            ),

                            "Random Seed": int(seed),

                            "Saturation Flow": (
                                saturation_flow
                            )
                        }
                    }

                    st.success(
                        "Optimization completed successfully."
                    )

                except ValueError as error:

                    st.error(str(error))

        if session_key not in st.session_state:

            st.info(
                "Configure the parameters and click "
                "Run Evolution Strategy to continue."
            )

            return

        # Retrieve last completed optimization
        saved = st.session_state[session_key]

        result = saved["result"]

        traffic_volume = saved["traffic_volume"]

        saturation_flow = saved["saturation_flow"]

        run_parameters = saved["parameters"]

        optimized_green = result["best_solution"]

        history = result["history"]

        execution_time = result["execution_time"]

        evaluations = result["evaluations"]
        if (
            run_parameters["Parent Population"] != MU
            or run_parameters["Offspring Population"] != LAMBDA
            or run_parameters["Generations"] != MAX_GENERATIONS
            or saturation_flow != nominal_saturation_flow
            or not np.array_equal(traffic_volume, default_traffic)
        ):
            st.caption("Exploratory result: not directly comparable with the standard group experiment.")

        st.caption(
            "Results correspond to the most recent "
            "submitted optimization configuration."
        )


    # ==================================================
    # EVALUATE EXISTING AND OPTIMIZED SCHEDULES
    # ==================================================

    original_delays = calculate_hcm_delay(
        original_green,
        traffic_volume,
        saturation_flow
    )

    optimized_delays = calculate_hcm_delay(
        optimized_green,
        traffic_volume,
        saturation_flow
    )

    baseline_delay = calculate_average_delay(
        original_green,
        traffic_volume,
        saturation_flow
    )

    optimized_delay = calculate_average_delay(
        optimized_green,
        traffic_volume,
        saturation_flow
    )

    reduction = calculate_improvement(
        baseline_delay,
        optimized_delay
    )

    cycle_length = calculate_cycle_length(
        optimized_green
    )

    convergence_gen = convergence_generation(
        history
    )

    degree_of_saturation = (
        calculate_degree_of_saturation(
            optimized_green,
            traffic_volume,
            saturation_flow
        )
    )

    st.divider()


    # ==================================================
    # PERFORMANCE INDICATORS
    # ==================================================

    st.markdown("### Optimization Results")

    cols = st.columns(4)

    cols[0].metric(
        "Existing Average Delay",
        f"{baseline_delay:.3f} s/veh"
    )

    cols[1].metric(
        "Optimized Average Delay",
        f"{optimized_delay:.3f} s/veh",
        delta=(
            f"{optimized_delay - baseline_delay:.3f} s/veh"
        ),
        delta_color="inverse"
    )

    cols[2].metric(
        "Delay Reduction",
        f"{reduction:.2f}%"
    )

    cols[3].metric(
        "Optimized Cycle",
        f"{cycle_length:.2f} s"
    )

    cols = st.columns(4)

    cols[0].metric(
        "Maximum Approach Delay",
        f"{np.max(optimized_delays):.3f} s/veh"
    )

    cols[1].metric(
        "Execution Time",
        f"{execution_time:.3f} s"
    )

    cols[2].metric(
        "Fitness Evaluations",
        f"{evaluations:,}"
    )

    cols[3].metric(
        "Convergence Generation",
        convergence_gen
    )

    st.caption(
        "Convergence generation is the first generation "
        "within 1% of the final best fitness."
    )

    if is_feasible(optimized_green):

        st.success(
            "Optimized schedule satisfies all "
            "green time and cycle length constraints."
        )

    else:

        st.error(
            "Optimized schedule violates one or "
            "more timing constraints."
        )

    if np.max(degree_of_saturation) > 1:

        st.warning(
            "At least one approach remains "
            "oversaturated under the selected "
            "traffic and capacity assumptions."
        )


    # ==================================================
    # CONVERGENCE CURVE
    # ==================================================

    st.divider()

    st.markdown("### Convergence Analysis")

    fig_convergence = go.Figure()

    fig_convergence.add_trace(
        go.Scatter(
            x=history["Generation"],
            y=history["Best_Fitness"],
            name="Best Fitness",
            mode="lines",
            line=dict(
                color=BLUE,
                width=2
            )
        )
    )

    fig_convergence.add_trace(
        go.Scatter(
            x=history["Generation"],
            y=history["Mean_Fitness"],
            name="Mean Fitness",
            mode="lines",
            line=dict(
                color=ORANGE,
                dash="dash"
            )
        )
    )

    fig_convergence.add_hline(
        y=baseline_delay,
        line_dash="dot",
        line_color=GRAY,
        annotation_text="Existing Delay"
    )

    fig_convergence.update_layout(
        xaxis_title="Generation",
        yaxis_title="Average Vehicle Delay (s/veh)",
        height=400,
        legend=dict(
            orientation="h",
            y=1.12
        )
    )

    st.plotly_chart(
        fig_convergence,
        use_container_width=True
    )


    # ==================================================
    # SIGNAL TIMING COMPARISON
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
                y=optimized_green,
                name="Optimized",
                marker_color=GREEN
            )
        )

        fig_timing.update_layout(
            barmode="group",
            xaxis_title="Traffic Approach",
            yaxis_title="Green Duration (s)",
            height=350
        )

        st.plotly_chart(
            fig_timing,
            use_container_width=True
        )


    # ==================================================
    # APPROACH DELAY COMPARISON
    # ==================================================

    with right:

        st.markdown(
            "### Individual Approach Delay"
        )

        fig_delay = go.Figure()

        fig_delay.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=original_delays,
                name="Existing",
                marker_color=GRAY
            )
        )

        fig_delay.add_trace(
            go.Bar(
                x=APPROACH_ORDER,
                y=optimized_delays,
                name="Optimized",
                marker_color=BLUE
            )
        )

        fig_delay.update_layout(
            barmode="group",
            xaxis_title="Traffic Approach",
            yaxis_title="Average Delay (s/veh)",
            height=350
        )

        st.plotly_chart(
            fig_delay,
            use_container_width=True
        )


    # ==================================================
    # MUTATION STEP SIZE ADAPTATION
    # ==================================================

    st.markdown(
        "### Mutation Step Size Self-Adaptation"
    )

    fig_sigma = go.Figure()

    fig_sigma.add_trace(
        go.Scatter(
            x=history["Generation"],
            y=history["Mean_Sigma"],
            mode="lines",
            name="Mean Sigma",
            line=dict(
                color=GREEN,
                width=2
            )
        )
    )

    fig_sigma.update_layout(
        xaxis_title="Generation",
        yaxis_title="Mean Mutation Step Size (σ)",
        height=320
    )

    st.plotly_chart(
        fig_sigma,
        use_container_width=True
    )


    # ==================================================
    # DETAILED OPTIMIZATION RESULTS
    # ==================================================

    st.divider()

    st.markdown("### Detailed Signal Schedule")

    schedule_df = pd.DataFrame({
        "Approach": APPROACH_ORDER,

        "Traffic Volume (veh/h)": traffic_volume,

        "Existing Green (s)": original_green,

        "Optimized Green (s)": optimized_green,

        "Existing Delay (s/veh)": original_delays,

        "Optimized Delay (s/veh)": optimized_delays,

        "Degree of Saturation": degree_of_saturation
    })

    st.dataframe(
        schedule_df.round(4),
        use_container_width=True,
        hide_index=True
    )


    # ==================================================
    # RUN CONFIGURATION
    # ==================================================

    with st.expander("Optimization Configuration"):

        parameter_df = pd.DataFrame({
            "Parameter": list(
                run_parameters.keys()
            ),
            "Value": list(
                run_parameters.values()
            )
        })

        st.dataframe(
            parameter_df,
            use_container_width=True,
            hide_index=True
        )


    # ==================================================
    # DOWNLOAD RESULTS
    # ==================================================

    col1, col2 = st.columns(2)

    col1.download_button(
        "Download Optimized Schedule",
        data=schedule_df.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"ES_schedule_intersection_"
            f"{intersection}.csv"
        ),

        mime="text/csv"
    )

    col2.download_button(
        "Download Convergence History",
        data=history.to_csv(
            index=False
        ).encode("utf-8"),

        file_name=(
            f"ES_convergence_intersection_"
            f"{intersection}.csv"
        ),

        mime="text/csv"
    )
