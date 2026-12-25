
import streamlit as st

from pathlib import Path
from importlib import import_module


# ==================================================
# STREAMLIT PAGE CONFIGURATION
# ==================================================

def main():

    st.set_page_config(
        page_title="Smart City Traffic Light Scheduling",
        page_icon="🚦",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    BASE_DIR = Path(__file__).resolve().parent


    # ==================================================
    # IMPORT UPDATED PROJECT CONFIGURATION
    # ==================================================

    from algorithms.traffic_model import (
        EFFECTIVE_LANES,
        SATURATION_FLOW_PER_LANE,
        get_saturation_flow
    )

    from algorithms.single_objective_es import (
        MU,
        LAMBDA,
        MAX_GENERATIONS,
        SO_EVALUATION_BUDGET
    )

    from algorithms.multi_objective_es import (
        MO_MU,
        MO_LAMBDA,
        MO_MAX_GENERATIONS,
        MO_EVALUATION_BUDGET
    )

    from utils.data_loader import (
        check_data_files
    )


    # ==================================================
    # CUSTOM DASHBOARD STYLING
    # ==================================================

    st.markdown(
        """
        <style>

        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }

        [data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 18px;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #E2E8F0;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


    # ==================================================
    # EXPERIMENTAL DATA VALIDATION
    # ==================================================

    data_status = check_data_files()


    # ==================================================
    # SIDEBAR NAVIGATION
    # ==================================================

    with st.sidebar:

        st.title("🚦 Traffic ES")

        st.caption(
            "Smart City Traffic Light Scheduling"
        )

        st.divider()

        selected_page = st.radio(
            "Navigation",
            [
                "Overview",
                "Single-objective ES",
                "Multi-objective ES",
                "Performance Analysis"
            ]
        )

        st.divider()

        intersection = st.selectbox(
            "Select Intersection",
            options=[1, 2],
            format_func=lambda x: f"Intersection {x}"
        )

        # Intersection-specific configuration
        saturation_flow = get_saturation_flow(
            intersection
        )

        effective_lanes = EFFECTIVE_LANES[
            intersection
        ]

        st.markdown("#### Intersection Configuration")

        st.write(
            f"Effective lanes per approach: "
            f"**{effective_lanes}**"
        )

        st.write(
            f"Saturation flow per lane: "
            f"**{SATURATION_FLOW_PER_LANE:,} veh/h**"
        )

        st.write(
            f"Saturation flow per approach: "
            f"**{saturation_flow:,} veh/h**"
        )

        st.divider()


        # ==================================================
        # STANDARD EXPERIMENTAL CONFIGURATION
        # ==================================================

        with st.expander("Experimental Configuration"):

            st.markdown("**Single-objective ES**")

            st.write(
                f"Parent population: {MU}"
            )

            st.write(
                f"Offspring population: {LAMBDA}"
            )

            st.write(
                f"Generations: {MAX_GENERATIONS}"
            )

            st.write(
                f"Fitness evaluations: "
                f"{SO_EVALUATION_BUDGET:,}"
            )

            st.write(
                "Independent runs per intersection: 30"
            )

            st.divider()

            st.markdown("**Multi-objective ES**")

            st.write(
                f"Parent population: {MO_MU}"
            )

            st.write(
                f"Offspring population: {MO_LAMBDA}"
            )

            st.write(
                f"Generations: {MO_MAX_GENERATIONS}"
            )

            st.write(
                f"Fitness evaluations: "
                f"{MO_EVALUATION_BUDGET:,}"
            )

            st.write(
                "Independent runs per intersection: 30"
            )

            st.caption(
                "Evaluation counts include the "
                "initial population."
            )


        # ==================================================
        # DATA AVAILABILITY STATUS
        # ==================================================

        with st.expander("Experimental Data Status"):

            if data_status["all_files_available"]:

                st.success(
                    f"{data_status['available_files']}/"
                    f"{data_status['expected_files']} "
                    "CSV files available."
                )

            else:

                st.warning(
                    f"{data_status['available_files']}/"
                    f"{data_status['expected_files']} "
                    "CSV files available."
                )

                st.write("Missing files:")

                for filename in data_status["missing_files"]:

                    st.write(f"- {filename}")


        # ==================================================
        # CASE STUDY INFORMATION
        # ==================================================

        st.divider()

        st.markdown("#### Case Study")

        st.write(
            "Dhahran, Saudi Arabia"
        )

        st.caption(
            "Traffic signal optimization using "
            "Evolution Strategy and a simplified "
            "Highway Capacity Manual delay model."
        )

        st.caption(
            "Intersections are optimized independently "
            "using four sequential traffic signal phases."
        )


    # ==================================================
    # MAIN APPLICATION HEADER
    # ==================================================

    st.title(
        "Smart City Traffic Light Scheduling"
    )

    st.caption(
        "Single-objective and Multi-objective "
        "Evolution Strategy"
    )

    st.divider()


    # ==================================================
    # DATA AVAILABILITY WARNING
    # ==================================================

    if not data_status["all_files_available"]:

        st.warning(
            "Some experimental data files are missing. "
            "Certain dashboard results may be unavailable. "
            "Check Experimental Data Status in the sidebar."
        )


    # ==================================================
    # PAGE ROUTING
    # ==================================================

    page_modules = {

        "Overview": "overview",

        "Single-objective ES": "single_objective",

        "Multi-objective ES": "multi_objective",

        "Performance Analysis": "performance"

    }

    module_name = page_modules[selected_page]

    module_path = (
        BASE_DIR / "views" / f"{module_name}.py"
    )

    # Validate dashboard page availability
    if not module_path.is_file():

        st.subheader(selected_page)

        st.error(
            f"Dashboard page not found: "
            f"views/{module_name}.py"
        )

        st.write(
            f"Selected intersection: {intersection}"
        )

    else:

        try:

            # Load selected dashboard module
            page_module = import_module(
                f"views.{module_name}"
            )

            # Validate page rendering function
            if not callable(
                getattr(page_module, "render", None)
            ):

                st.error(
                    "The selected dashboard page "
                    "does not contain a valid "
                    "render function."
                )

            else:

                # Render selected dashboard page
                page_module.render(intersection)

        except FileNotFoundError as error:

            st.error(
                "The selected page requires an "
                "experimental data file that is missing."
            )

            st.code(str(error))

        except ImportError as error:

            st.error(
                "Unable to load the selected dashboard "
                "module. Check the project files "
                "and installed dependencies."
            )

            st.code(str(error))

        except KeyError as error:

            st.error(
                "The selected dashboard page could not "
                "find an expected data column or value. "
                "Check that the latest CSV files and "
                "Python modules have been uploaded."
            )

            st.code(str(error))

        except ValueError as error:

            st.error(
                "The selected dashboard page encountered "
                "an invalid data value or configuration."
            )

            st.code(str(error))


    # ==================================================
    # FOOTER
    # ==================================================

    st.divider()

    st.caption(
        "Evolutionary Computing Project | "
        "Evolution Strategy | "
        "Dhahran Traffic Signal Optimization"
    )


# ==================================================
# APPLICATION ENTRY POINT
# ==================================================

if __name__ == "__main__":

    main()
