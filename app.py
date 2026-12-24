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

    # Handle pages not yet implemented
    if not module_path.is_file():

        st.subheader(selected_page)

        st.info(
            "This dashboard page is currently "
            "under development."
        )

        st.write(
            f"Selected intersection: {intersection}"
        )

    else:

        page_module = import_module(
            f"views.{module_name}"
        )

        page_module.render(intersection)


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
