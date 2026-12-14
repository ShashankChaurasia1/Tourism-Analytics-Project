from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


@dataclass
class RecommendationModel:
    strategy: str
    item_column: str
    matrix: csr_matrix
    user_ids: tuple[str, ...]
    item_ids: tuple[str, ...]
    user_positions: dict[str, int]
    item_positions: dict[str, int]
    item_labels: dict[str, str]
    item_means: np.ndarray
    item_counts: np.ndarray
    nearest_neighbors: NearestNeighbors


@st.cache_resource(show_spinner="Building the recommendation model...")
def get_recommender_model(
    frame: pd.DataFrame, strategy: str = "attraction"
) -> RecommendationModel:
    """Fit user-item cosine KNN over attractions or the original visit modes."""
    if strategy not in {"attraction", "mode"}:
        raise ValueError("Choose either the attraction or visit-mode strategy.")

    if strategy == "attraction" and "AttractionId" in frame:
        item_column = "AttractionId"
        label_column = "Attraction"
    elif "VisitModeName" in frame:
        item_column = "VisitModeName"
        label_column = "VisitModeName"
    else:
        raise ValueError(
            "Attraction IDs and visit-mode values are both unavailable."
        )

    required = {"UserId", item_column, "Rating"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            "Cannot build recommendations; missing columns: "
            + ", ".join(sorted(missing))
        )

    ratings = frame[["UserId", item_column, "Rating"]].dropna().copy()
    ratings["_user"] = ratings["UserId"].astype(str)
    ratings["_item"] = ratings[item_column].astype(str)
    ratings["Rating"] = pd.to_numeric(ratings["Rating"], errors="coerce")
    ratings = ratings[ratings["Rating"].between(1, 5)]
    ratings = (
        ratings.groupby(["_user", "_item"], as_index=False)["Rating"].mean()
    )
    if ratings.empty:
        raise ValueError("No valid user-item ratings are available.")

    user_ids = tuple(sorted(ratings["_user"].unique()))
    item_ids = tuple(sorted(ratings["_item"].unique()))
    user_positions = {value: index for index, value in enumerate(user_ids)}
    item_positions = {value: index for index, value in enumerate(item_ids)}

    row_indices = ratings["_user"].map(user_positions).to_numpy()
    column_indices = ratings["_item"].map(item_positions).to_numpy()
    values = ratings["Rating"].to_numpy(dtype=np.float32)
    matrix = csr_matrix(
        (values, (row_indices, column_indices)),
        shape=(len(user_ids), len(item_ids)),
        dtype=np.float32,
    )
    matrix.sort_indices()

    summary = ratings.groupby("_item")["Rating"].agg(["mean", "count"])
    item_means = np.zeros(len(item_ids), dtype=np.float32)
    item_counts = np.zeros(len(item_ids), dtype=np.int64)
    for item_id, position in item_positions.items():
        item_means[position] = float(summary.loc[item_id, "mean"])
        item_counts[position] = int(summary.loc[item_id, "count"])

    if label_column in frame:
        names = frame[[item_column, label_column]].copy()
        names["_item"] = frame[item_column].astype("string")
        names = names.dropna(subset=[label_column]).drop_duplicates("_item")
        item_labels = dict(
            zip(names["_item"].astype(str), names[label_column].astype(str))
        )
    else:
        item_labels = {}
    for item_id in item_ids:
        item_labels.setdefault(item_id, item_id)

    neighbor_count = min(6, len(user_ids))
    nearest_neighbors = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_neighbors=neighbor_count,
        n_jobs=1,
    )
    nearest_neighbors.fit(matrix)
    return RecommendationModel(
        strategy=strategy,
        item_column=item_column,
        matrix=matrix,
        user_ids=user_ids,
        item_ids=item_ids,
        user_positions=user_positions,
        item_positions=item_positions,
        item_labels=item_labels,
        item_means=item_means,
        item_counts=item_counts,
        nearest_neighbors=nearest_neighbors,
    )


def _recommend_from_row(
    model: RecommendationModel,
    user_position: int,
    query_row: csr_matrix,
    *,
    top_n: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    seen = set(query_row.indices.tolist())
    neighbor_count = min(6, len(model.user_ids))
    similar_records: list[dict[str, Any]] = []
    weighted_scores = np.zeros(len(model.item_ids), dtype=np.float64)

    if query_row.nnz > 0 and len(model.user_ids) > 1:
        distances, indices = model.nearest_neighbors.kneighbors(
            query_row, n_neighbors=neighbor_count
        )
        positions = [
            int(position)
            for position in indices[0]
            if int(position) != user_position
        ][:5]
        position_to_distance = {
            int(position): float(distance)
            for position, distance in zip(indices[0], distances[0])
        }
        weights = np.array(
            [
                max(0.0, 1.0 - position_to_distance[position])
                for position in positions
            ],
            dtype=np.float64,
        )
        for position, weight in zip(positions, weights):
            similar_records.append(
                {
                    "UserId": model.user_ids[position],
                    "CosineSimilarity": weight,
                }
            )

        if positions and weights.sum() > 0:
            neighbor_ratings = model.matrix[positions]
            weighted_sum = np.asarray(
                neighbor_ratings.multiply(weights[:, None]).sum(axis=0)
            ).ravel()
            rated_weights = np.asarray(
                (neighbor_ratings > 0).multiply(weights[:, None]).sum(axis=0)
            ).ravel()
            weighted_scores = np.divide(
                weighted_sum,
                rated_weights,
                out=np.zeros_like(weighted_sum),
                where=rated_weights > 0,
            )

    available = np.ones(len(model.item_ids), dtype=bool)
    if seen:
        available[list(seen)] = False

    # Use neighbor estimates first, then fill any remaining slots with item popularity.
    scores = weighted_scores.copy()
    scores[(scores <= 0) & available] = model.item_means[
        (scores <= 0) & available
    ]
    scores[~available] = 0
    candidate_positions = np.flatnonzero((scores > 0) & available)
    ranked = sorted(
        candidate_positions,
        key=lambda index: (
            -float(scores[index]),
            -int(model.item_counts[index]),
            model.item_ids[index],
        ),
    )[:top_n]

    recommendation_records = [
        {
            "ItemId": model.item_ids[position],
            "Experience": model.item_labels[model.item_ids[position]],
            "RecommendationScore": round(float(scores[position]), 4),
            "AverageRating": round(float(model.item_means[position]), 2),
            "RatingCount": int(model.item_counts[position]),
        }
        for position in ranked
    ]
    recommendations = pd.DataFrame(
        recommendation_records,
        columns=[
            "ItemId",
            "Experience",
            "RecommendationScore",
            "AverageRating",
            "RatingCount",
        ],
    )
    similar_users = pd.DataFrame(
        similar_records, columns=["UserId", "CosineSimilarity"]
    )
    if not similar_users.empty:
        similar_users["CosineSimilarity"] = similar_users[
            "CosineSimilarity"
        ].round(4)
    return recommendations, similar_users


def recommend_for_user(
    model: RecommendationModel,
    user_id: str,
    *,
    top_n: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    user_position = model.user_positions.get(str(user_id))
    if user_position is None:
        empty_row = csr_matrix((1, len(model.item_ids)), dtype=np.float32)
        recommendations, similar_users = _recommend_from_row(
            model, -1, empty_row, top_n=top_n
        )
        return recommendations, similar_users, False
    row = model.matrix.getrow(user_position)
    recommendations, similar_users = _recommend_from_row(
        model, user_position, row, top_n=top_n
    )
    return recommendations, similar_users, row.nnz > 0


@st.cache_data(show_spinner=False)
def evaluate_recommender(
    frame: pd.DataFrame,
    *,
    strategy: str = "attraction",
    top_n: int = 5,
    sample_size: int = 200,
) -> dict[str, float | int]:
    """Evaluate deterministic leave-one-out recommendations on a user sample."""
    model = get_recommender_model(frame, strategy)
    if len(model.item_ids) == 0:
        raise ValueError("The item catalog is empty.")

    eligible: list[tuple[int, np.ndarray, np.ndarray]] = []
    for user_position in range(len(model.user_ids)):
        row = model.matrix.getrow(user_position)
        rated_positions = row.indices
        values = row.data
        positive = rated_positions[values >= 4]
        if len(rated_positions) > 1 and len(positive) > 0:
            eligible.append((user_position, rated_positions, values))

    if not eligible:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "catalog_coverage": 0.0,
            "evaluated_users": 0,
        }

    rng = np.random.default_rng(42)
    if len(eligible) > sample_size:
        chosen = np.sort(rng.choice(len(eligible), size=sample_size, replace=False))
        eligible = [eligible[int(index)] for index in chosen]

    precisions: list[float] = []
    recalls: list[float] = []
    recommended_catalog: set[str] = set()

    for user_position, rated_positions, values in eligible:
        relevant_positions = rated_positions[values >= 4]
        holdout_count = max(1, int(np.ceil(len(rated_positions) * 0.2)))
        held_out = [int(rng.choice(relevant_positions))]
        additional = [
            int(position)
            for position in rated_positions
            if position not in held_out
        ]
        if len(held_out) < holdout_count and additional:
            extra_count = min(holdout_count - len(held_out), len(additional))
            held_out.extend(
                int(position)
                for position in rng.choice(
                    additional, size=extra_count, replace=False
                )
            )

        train_row = model.matrix.getrow(user_position).tolil(copy=True)
        train_row[0, held_out] = 0
        train_row = train_row.tocsr()
        recommendations, _ = _recommend_from_row(
            model,
            user_position,
            train_row,
            top_n=top_n,
        )
        recommended_positions = [
            model.item_positions[item_id]
            for item_id in recommendations.get("ItemId", pd.Series(dtype=str))
        ]
        relevant_set = set(
            int(position)
            for position, rating in zip(rated_positions, values)
            if position in held_out and rating >= 4
        )
        hits = len(set(recommended_positions).intersection(relevant_set))
        precisions.append(hits / top_n)
        recalls.append(hits / len(relevant_set) if relevant_set else 0.0)
        recommended_catalog.update(
            str(item_id) for item_id in recommendations.get("ItemId", [])
        )

    precision = float(np.mean(precisions)) if precisions else 0.0
    recall = float(np.mean(recalls)) if recalls else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "catalog_coverage": len(recommended_catalog) / len(model.item_ids),
        "evaluated_users": len(eligible),
    }
