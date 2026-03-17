from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.platform.core.dataset import Dataset


class HybridProfileGenerator:
    name = "hybrid_profile"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        smoothing: float = 1.0,
        show_progress: bool = False,
    ) -> None:
        self.weights = weights or {
            "genre_before": 0.3,
            "author_before": 0.3,
            "genre_post": 0.2,
            "author_post": 0.2,
        }
        self.smoothing = smoothing
        self.show_progress = show_progress

    def generate(
        self,
        dataset: Dataset,
        user_ids: np.ndarray,
        features: pd.DataFrame,
        k: int,
        seed: int,
    ) -> pd.DataFrame:
        del seed

        user_genre_before = features[features["feature_type"] == "user_genre_profile_before"][
            ["user_id", "genre_id", "value"]
        ].copy()

        user_author_before = features[features["feature_type"] == "user_author_profile_before"][
            ["user_id", "author_id", "value"]
        ].copy()

        user_genre_post = features[features["feature_type"] == "user_genre_profile_post"][
            ["user_id", "genre_id", "value"]
        ].copy()

        user_author_post = features[features["feature_type"] == "user_author_profile_post"][
            ["user_id", "author_id", "value"]
        ].copy()

        edition_pop = features[features["feature_type"] == "edition_popularity_all"][
            ["edition_id", "value"]
        ].copy()

        pop_map = {
            int(row["edition_id"]): float(row["value"])
            for row in edition_pop.to_dict(orient="records")
        }

        edition_genres = dataset.book_genres_df.rename(columns={"book_id": "edition_id"})
        editions_with_authors = dataset.catalog_df[["edition_id", "author_id"]].dropna()

        genre_to_edition = dataset.catalog_df[["edition_id"]].copy()
        genre_to_edition = genre_to_edition.merge(
            edition_genres[["edition_id", "genre_id"]], on="edition_id", how="inner"
        )
        genre_to_edition["pop"] = genre_to_edition["edition_id"].map(pop_map).fillna(0.0)
        genre_to_edition = genre_to_edition.sort_values(
            ["genre_id", "pop", "edition_id"], ascending=[True, False, True]
        )
        top_per_genre = max(k * 5, 200)
        genre_to_editions: dict[int, list[tuple[int, float]]] = {}
        for genre_id, group in genre_to_edition.groupby("genre_id"):
            rows = group.head(top_per_genre)
            genre_to_editions[int(genre_id)] = [
                (int(edition_id), float(pop))
                for edition_id, pop in zip(rows["edition_id"].tolist(), rows["pop"].tolist())
            ]

        author_to_edition = dataset.catalog_df[["edition_id", "author_id"]].copy()
        author_to_edition["pop"] = author_to_edition["edition_id"].map(pop_map).fillna(0.0)
        author_to_edition = author_to_edition.sort_values(
            ["author_id", "pop", "edition_id"], ascending=[True, False, True]
        )
        top_per_author = max(k * 5, 200)
        author_to_editions: dict[int, list[tuple[int, float]]] = {}
        for author_id, group in author_to_edition.groupby("author_id"):
            rows = group.head(top_per_author)
            author_to_editions[int(author_id)] = [
                (int(edition_id), float(pop))
                for edition_id, pop in zip(rows["edition_id"].tolist(), rows["pop"].tolist())
            ]

        rows: list[dict[str, int | float | str]] = []
        for user_id in tqdm(
            user_ids,
            desc=f"{self.name}_users",
            leave=False,
            dynamic_ncols=True,
            disable=not (self.show_progress and sys.stdout.isatty()),
            file=sys.stdout,
        ):
            score_by_edition: dict[int, float] = {}

            if self.weights.get("genre_before", 0) > 0:
                user_genre_prof = user_genre_before[user_genre_before["user_id"] == user_id]
                for _, row in user_genre_prof.iterrows():
                    genre_id = int(row["genre_id"])
                    weight = float(row["value"]) * self.weights["genre_before"]
                    for edition_id, pop in genre_to_editions.get(genre_id, []):
                        score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                            weight * (pop + self.smoothing)
                        )

            if self.weights.get("author_before", 0) > 0:
                user_author_prof = user_author_before[user_author_before["user_id"] == user_id]
                for _, row in user_author_prof.iterrows():
                    author_id = int(row["author_id"])
                    weight = float(row["value"]) * self.weights["author_before"]
                    for edition_id, pop in author_to_editions.get(author_id, []):
                        score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                            weight * (pop + self.smoothing)
                        )

            if self.weights.get("genre_post", 0) > 0:
                user_genre_prof = user_genre_post[user_genre_post["user_id"] == user_id]
                for _, row in user_genre_prof.iterrows():
                    genre_id = int(row["genre_id"])
                    weight = float(row["value"]) * self.weights["genre_post"]
                    for edition_id, pop in genre_to_editions.get(genre_id, []):
                        score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                            weight * (pop + self.smoothing)
                        )

            if self.weights.get("author_post", 0) > 0:
                user_author_prof = user_author_post[user_author_post["user_id"] == user_id]
                for _, row in user_author_prof.iterrows():
                    author_id = int(row["author_id"])
                    weight = float(row["value"]) * self.weights["author_post"]
                    for edition_id, pop in author_to_editions.get(author_id, []):
                        score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                            weight * (pop + self.smoothing)
                        )

            top_items = sorted(score_by_edition.items(), key=lambda x: (-x[1], x[0]))[:k]
            for edition_id, score in top_items:
                rows.append(
                    {
                        "user_id": int(user_id),
                        "edition_id": int(edition_id),
                        "score": float(score),
                        "source": self.name,
                    }
                )

        if not rows:
            return pd.DataFrame(columns=["user_id", "edition_id", "score", "source"])

        return pd.DataFrame(rows, columns=["user_id", "edition_id", "score", "source"])