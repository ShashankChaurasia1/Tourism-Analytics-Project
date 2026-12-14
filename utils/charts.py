from __future__ import annotations

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure


PALETTE = ["#1B6F69", "#65A99F", "#E0A64B", "#64748B", "#A9C6C1"]


def _figure(fig: Figure) -> Figure:
    fig.update_layout(
        template="plotly_white",
        colorway=PALETTE,
        margin=dict(l=12, r=12, t=48, b=12),
    )
    return fig


def visits_by_mode_chart(frame: pd.DataFrame) -> Figure | None:
    if "VisitModeName" not in frame:
        return None
    counts = (
        frame[frame["VisitModeName"].ne("Unknown")]
        .groupby("VisitModeName", dropna=True)
        .size()
        .reset_index(name="Visits")
        .sort_values("Visits", ascending=False)
    )
    if counts.empty:
        return None
    return _figure(
        px.bar(
            counts,
            x="VisitModeName",
            y="Visits",
            color="VisitModeName",
            labels={"VisitModeName": "Visit mode"},
            title="Tourism transactions by visit mode",
        )
    ).update_layout(showlegend=False)


def rating_by_mode_chart(frame: pd.DataFrame) -> Figure | None:
    if not {"VisitModeName", "Rating"}.issubset(frame.columns):
        return None
    grouped = (
        frame[frame["VisitModeName"].ne("Unknown")]
        .groupby("VisitModeName", as_index=False)
        .agg(AverageRating=("Rating", "mean"), Visits=("Rating", "size"))
        .sort_values("AverageRating", ascending=False)
    )
    if grouped.empty:
        return None
    fig = px.bar(
        grouped,
        x="VisitModeName",
        y="AverageRating",
        color="VisitModeName",
        hover_data=["Visits"],
        labels={"VisitModeName": "Visit mode", "AverageRating": "Average rating"},
        title="Average rating by visit mode",
    )
    fig.update_yaxes(range=[0, 5])
    return _figure(fig).update_layout(showlegend=False)


def yearly_trend_chart(frame: pd.DataFrame) -> Figure | None:
    valid = frame.dropna(subset=["VisitYear"])
    if valid.empty:
        return None
    grouped = (
        valid.groupby("VisitYear")
        .size()
        .rename("Visits")
        .reset_index()
        .sort_values("VisitYear")
    )
    grouped["VisitYear"] = grouped["VisitYear"].astype(int).astype(str)
    return _figure(
        px.line(
            grouped,
            x="VisitYear",
            y="Visits",
            markers=True,
            labels={"VisitYear": "Year"},
            title="Tourism transactions by year",
        )
    )


def monthly_trend_chart(frame: pd.DataFrame) -> Figure | None:
    valid = frame.dropna(subset=["VisitMonth"])
    if valid.empty:
        return None
    grouped = (
        valid.groupby("VisitMonth")
        .size()
        .rename("Visits")
        .reindex(range(1, 13), fill_value=0)
        .rename_axis("VisitMonth")
        .reset_index()
    )
    return _figure(
        px.line(
            grouped,
            x="VisitMonth",
            y="Visits",
            markers=True,
            labels={"VisitMonth": "Month"},
            title="Tourism transactions by month",
        )
    )


def top_attractions_chart(frame: pd.DataFrame) -> Figure | None:
    label_column = "Attraction" if "Attraction" in frame else "AttractionId"
    if label_column not in frame:
        return None
    grouped = (
        frame[frame[label_column].ne("Unknown")]
        .groupby(label_column, as_index=False)
        .agg(AverageRating=("Rating", "mean"), Visits=("Rating", "size"))
        .sort_values(["AverageRating", "Visits"], ascending=[False, False])
        .head(10)
        .sort_values("AverageRating")
    )
    if grouped.empty:
        return None
    fig = px.bar(
        grouped,
        x="AverageRating",
        y=label_column,
        orientation="h",
        color="AverageRating",
        color_continuous_scale=["#B7D9D4", "#1B6F69"],
        hover_data=["Visits"],
        labels={label_column: "Attraction", "AverageRating": "Average rating"},
        title="Highest-rated attractions",
    )
    fig.update_xaxes(range=[0, 5])
    return _figure(fig).update_layout(coloraxis_showscale=False)


def rating_distribution_chart(frame: pd.DataFrame) -> Figure | None:
    distribution = (
        frame["Rating"]
        .round()
        .value_counts()
        .reindex(range(1, 6), fill_value=0)
        .rename_axis("Rating")
        .reset_index(name="Transactions")
    )
    if distribution["Transactions"].sum() == 0:
        return None
    return _figure(
        px.bar(
            distribution,
            x="Rating",
            y="Transactions",
            labels={"Rating": "Rating (1–5)"},
            title="Rating distribution",
        )
    )


def attraction_type_chart(frame: pd.DataFrame) -> Figure | None:
    if "AttractionTypeName" not in frame:
        return None
    grouped = (
        frame[frame["AttractionTypeName"].ne("Unknown")]
        .groupby("AttractionTypeName")
        .size()
        .rename("Visits")
        .reset_index()
        .sort_values("Visits", ascending=False)
    )
    if grouped.empty:
        return None
    fig = px.bar(
        grouped,
        x="AttractionTypeName",
        y="Visits",
        color="AttractionTypeName",
        labels={"AttractionTypeName": "Attraction type"},
        title="Visits by attraction type",
    )
    return _figure(fig).update_layout(showlegend=False)
