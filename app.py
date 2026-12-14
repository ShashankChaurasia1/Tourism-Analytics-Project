from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from plotly.graph_objects import Figure

from utils.charts import (
    attraction_type_chart,
    monthly_trend_chart,
    rating_distribution_chart,
    rating_by_mode_chart,
    top_attractions_chart,
    visits_by_mode_chart,
    yearly_trend_chart,
)
from utils.data import (
    DATA_FILE,
    filter_data,
    load_data,
    load_uploaded_data,
    unique_options,
)
from utils.recommender import (
    evaluate_recommender,
    get_recommender_model,
    recommend_for_user,
)


st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon=":material/explore:",
    layout="wide",
)

NAV_ITEMS = [
    "Home / Overview",
    "Data Explorer",
    "Visual Analytics",
    "Recommendation Engine",
    "Model Evaluation",
    "About",
]

with st.sidebar:
    st.title("Tourism analytics", anchor=False)
    page = st.radio("Navigate", NAV_ITEMS, label_visibility="visible")
    st.caption("Tourism Experience Analytics")

st.title(page, icon=":material/explore:")

try:
    data = load_data(str(DATA_FILE))
except FileNotFoundError:
    st.warning(
        "No consolidated dataset is installed yet. Upload your existing "
        "consolidated CSV to use the app, or build it from the nine Excel "
        "workbooks using the steps in README.md.",
        icon=":material/upload_file:",
    )
    uploaded_file = st.file_uploader(
        "Upload Tourism_Consolidated.csv",
        type=["csv"],
        help=(
            "Required columns include UserId and Rating, plus AttractionId "
            "or VisitModeName. The uploaded file is held in memory only."
        ),
    )
    if uploaded_file is None:
        st.info(
            "After preparing the file, you can also place it at "
            "`data/Tourism_Consolidated.csv` and reload the app."
        )
        st.code(
            "python -m utils.build_dataset "
            "--source-dir data/raw "
            "--output data/Tourism_Consolidated.csv",
            language="bash",
        )
        st.stop()
    try:
        data = load_uploaded_data(uploaded_file.getvalue())
        st.success("Uploaded tourism dataset loaded for this session.")
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not load the uploaded CSV: {error}")
        st.stop()
except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
    st.error(f"Could not load the consolidated dataset: {error}")
    st.stop()


def chart_slot(fig: Figure | None, empty_message: str) -> None:
    if fig is None:
        st.info(empty_message)
    else:
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_home(frame: pd.DataFrame) -> None:
    st.caption(
        "Explore tourism transactions, visitor preferences, and personalized "
        "attraction recommendations."
    )
    user_count = frame["UserId"].nunique()
    attraction_column = (
        "AttractionId" if "AttractionId" in frame else "Attraction"
    )
    attraction_count = frame[attraction_column].nunique()
    transaction_count = (
        frame["TransactionId"].nunique()
        if "TransactionId" in frame
        else len(frame)
    )
    average_rating = frame["Rating"].mean()

    metrics = st.columns(4)
    metrics[0].metric("Total users", f"{user_count:,}", border=True)
    metrics[1].metric("Attractions", f"{attraction_count:,}", border=True)
    metrics[2].metric("Transactions", f"{transaction_count:,}", border=True)
    metrics[3].metric(
        "Average rating",
        f"{average_rating:.2f} / 5" if pd.notna(average_rating) else "N/A",
        border=True,
    )

    st.subheader("Project overview")
    st.write(
        "This app turns the tourism notebook workflow into an interactive "
        "analytics tool. Explore a cleaned transaction dataset, compare visit "
        "patterns, and discover attractions with user-based collaborative "
        "filtering. Recommendations use attraction-level ratings by default; "
        "the original visit-mode model remains available as a fallback."
    )
    st.caption(
        f"Dataset: {len(frame):,} rows · "
        f"{frame['Rating'].notna().sum():,} valid ratings · "
        f"Source file: `data/Tourism_Consolidated.csv`"
    )


def render_data_explorer(frame: pd.DataFrame) -> None:
    st.caption(
        "Choose one or more values in each filter. An empty selection means all."
    )
    country_column = (
        "UserCountry"
        if frame["UserCountry"].ne("Unknown").any()
        else "AttractionCountry"
    )

    filters = st.columns(5)
    years = filters[0].multiselect(
        "Year", unique_options(frame, "VisitYear"), key="explorer_year"
    )
    months = filters[1].multiselect(
        "Month", unique_options(frame, "VisitMonth"), key="explorer_month"
    )
    modes = filters[2].multiselect(
        "Visit mode",
        unique_options(frame, "VisitModeName"),
        key="explorer_mode",
    )
    types = filters[3].multiselect(
        "Attraction type",
        unique_options(frame, "AttractionTypeName"),
        key="explorer_type",
    )
    countries = filters[4].multiselect(
        "Country",
        unique_options(frame, country_column),
        key="explorer_country",
    )

    filtered = filter_data(
        frame,
        years=years,
        months=months,
        modes=modes,
        attraction_types=types,
        countries=countries,
        country_column=country_column,
    )
    st.caption(f"{len(filtered):,} matching transactions")
    st.download_button(
        "Download filtered data",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="tourism_filtered.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    st.dataframe(
        filtered,
        hide_index=True,
        height=520,
        alt="Filtered tourism transaction records",
    )


def render_analytics(frame: pd.DataFrame) -> None:
    st.caption(
        "Charts summarize the currently loaded consolidated dataset."
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Visits by mode")
        chart_slot(
            visits_by_mode_chart(frame),
            "Visit mode values are not available in this dataset.",
        )
    with col2:
        st.subheader("Average rating by mode")
        chart_slot(
            rating_by_mode_chart(frame),
            "Visit mode values are not available in this dataset.",
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Yearly visits")
        chart_slot(
            yearly_trend_chart(frame),
            "Valid visit-year values are not available.",
        )
    with col2:
        st.subheader("Monthly visits")
        chart_slot(
            monthly_trend_chart(frame),
            "Valid visit-month values are not available.",
        )

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Top 10 attractions by rating")
        chart_slot(
            top_attractions_chart(frame),
            "Attraction names or ratings are not available.",
        )
    with col2:
        st.subheader("Rating distribution")
        chart_slot(
            rating_distribution_chart(frame),
            "Ratings are not available.",
        )

    st.subheader("Attraction types")
    chart_slot(
        attraction_type_chart(frame),
        "Attraction type values are not available.",
    )


def render_recommendations(frame: pd.DataFrame) -> None:
    users = sorted(frame["UserId"].dropna().astype(str).unique())
    query = st.text_input(
        "Search for a user ID",
        type="search",
        placeholder="Type at least one character",
        help="Search narrows the dropdown so large user lists stay manageable.",
    )
    if not query.strip():
        st.info("Enter a user ID or part of one to load matching users.")
        return

    matches = [user_id for user_id in users if query.casefold() in user_id.casefold()]
    if not matches:
        selected_user = query.strip()
        st.info(
            "No stored user matches this ID. The engine will use popularity-based "
            "recommendations because no rating history is available."
        )
    else:
        if len(matches) > 100:
            st.caption(f"Showing the first 100 of {len(matches):,} matches.")
            matches = matches[:100]
        selected_user = st.selectbox("Matching user IDs", matches)

    strategies = ["Attraction-based (recommended)"]
    if frame["VisitModeName"].ne("Unknown").any():
        strategies.append("Visit mode (original fallback)")
    strategy_label = st.selectbox("Recommendation method", strategies)
    item_strategy = "mode" if strategy_label.startswith("Visit mode") else "attraction"

    try:
        model = get_recommender_model(frame, item_strategy)
        recommendations, similar_users, has_history = recommend_for_user(
            model, selected_user, top_n=5
        )
    except ValueError as error:
        st.warning(str(error))
        return

    if not has_history:
        st.info(
            "This user has no usable ratings. Recommendations use overall "
            "item popularity, so no similar-user scores are available."
        )

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("Top 5 recommended experiences")
        if recommendations.empty:
            st.info("No unrated experiences are available for this user.")
        else:
            st.dataframe(
                recommendations,
                hide_index=True,
                alt="Five highest-ranked unrated tourism experiences",
            )
    with col2:
        st.subheader("Most similar users")
        if similar_users.empty:
            st.info("Similar users cannot be calculated for this selection.")
        else:
            st.dataframe(
                similar_users,
                hide_index=True,
                alt="Users most similar to the selected visitor",
            )

    if not recommendations.empty:
        fig = px.bar(
            recommendations.sort_values("RecommendationScore"),
            x="RecommendationScore",
            y="Experience",
            orientation="h",
            color="RecommendationScore",
            color_continuous_scale=["#B7D9D4", "#1B6F69"],
            labels={
                "RecommendationScore": "Predicted rating",
                "Experience": "Experience",
            },
            title="Recommendation scores",
        )
        fig.update_layout(
            template="plotly_white",
            coloraxis_showscale=False,
            margin=dict(l=12, r=12, t=48, b=12),
        )
        st.plotly_chart(
            fig,
            width="stretch",
            config={"displayModeBar": False},
        )


def render_evaluation(frame: pd.DataFrame) -> None:
    strategy_options = ["Attraction-based (recommended)"]
    if frame["VisitModeName"].ne("Unknown").any():
        strategy_options.append("Visit mode (original fallback)")
    method = st.selectbox("Evaluation method", strategy_options)
    strategy = "mode" if method.startswith("Visit mode") else "attraction"

    with st.spinner("Evaluating recommendations on a deterministic holdout sample..."):
        try:
            result = evaluate_recommender(
                frame,
                strategy=strategy,
                top_n=5,
                sample_size=200,
            )
        except ValueError as error:
            st.warning(str(error))
            return

    cards = st.columns(4)
    cards[0].metric("Precision@5", f"{result['precision']:.3f}", border=True)
    cards[1].metric("Recall@5", f"{result['recall']:.3f}", border=True)
    cards[2].metric("F1@5", f"{result['f1']:.3f}", border=True)
    cards[3].metric(
        "Catalog coverage",
        f"{result['catalog_coverage']:.1%}",
        border=True,
    )
    st.caption(
        f"Deterministic leave-one-out holdout on "
        f"{result['evaluated_users']:,} users; at most 200 users are sampled. "
        "A rating of 4 or 5 is considered relevant."
    )

    metric_data = pd.DataFrame(
        {
            "Metric": ["Precision@5", "Recall@5", "F1@5", "Catalog coverage"],
            "Score": [
                result["precision"],
                result["recall"],
                result["f1"],
                result["catalog_coverage"],
            ],
        }
    )
    fig = px.bar(
        metric_data,
        x="Metric",
        y="Score",
        color="Metric",
        color_discrete_sequence=["#1B6F69", "#65A99F", "#E0A64B", "#64748B"],
        range_y=[0, 1],
        title="Recommendation model evaluation",
    )
    fig.update_layout(
        template="plotly_white",
        showlegend=False,
        margin=dict(l=12, r=12, t=48, b=12),
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_about() -> None:
    st.subheader("About this project")
    st.write(
        "Tourism Experience Analytics combines exploratory analysis with "
        "user-based collaborative filtering. Attraction-level recommendations "
        "compare users' ratings across individual attractions. The original "
        "visit-mode approach compares only broad visit categories, so it has "
        "far fewer and less specific recommendation candidates."
    )
    st.markdown(
        """
        **Technology:** Python, Streamlit, pandas, NumPy, SciPy,
        scikit-learn, Plotly, and openpyxl  
        **Data source:** The nine tourism Excel workbooks provided with the
        original notebook, consolidated into `data/Tourism_Consolidated.csv`.
        """
    )

    st.markdown("**Project author:** Shashank Chaurasia")


if page == "Home / Overview":
    render_home(data)
elif page == "Data Explorer":
    render_data_explorer(data)
elif page == "Visual Analytics":
    render_analytics(data)
elif page == "Recommendation Engine":
    render_recommendations(data)
elif page == "Model Evaluation":
    render_evaluation(data)
else:
    render_about()
