
"""Recent-genre affinity generator for participant solution."""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.platform.core.dataset import Dataset


class RecentGenrePopularityGenerator:
    """Generate candidates by projecting recent user genre affinities to editions."""

    name = "recent_genre"

    def __init__(
        self,
        recent_days: float = 45.0,
        genre_smoothing: float = 1.0,
        show_progress: bool = False,
    ) -> None:
        self.recent_days = int(recent_days)
        self.genre_smoothing = float(genre_smoothing)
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

        positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])].copy()
        if positives.empty:
            return pd.DataFrame(columns=["user_id", "edition_id", "score", "source"])

        max_ts = pd.to_datetime(positives["event_ts"], errors="coerce").max()
        if pd.isna(max_ts):
            recent = positives.copy()
        else:
            cutoff = max_ts - pd.Timedelta(days=self.recent_days)
            recent = positives[pd.to_datetime(positives["event_ts"], errors="coerce") >= cutoff].copy()

        if recent.empty:
            return pd.DataFrame(columns=["user_id", "edition_id", "score", "source"])

        edition_pop = features[features["feature_type"] == "edition_popularity_recent"][["edition_id", "value"]].copy()
        if edition_pop.empty:
            edition_pop = (
                recent.groupby("edition_id", as_index=False)["user_id"]
                .nunique()
                .rename(columns={"user_id": "value"})
            )
        pop_map = {
            int(row["edition_id"]): float(row["value"])
            for row in edition_pop.to_dict(orient="records")
        }

        recent_genres = recent[["user_id", "edition_id"]].drop_duplicates().merge(
            dataset.catalog_df[["edition_id", "book_id"]],
            on="edition_id",
            how="inner",
        )
        recent_genres = recent_genres.merge(
            dataset.book_genres_df[["book_id", "genre_id"]],
            on="book_id",
            how="inner",
        )
        user_profile = (
            recent_genres.groupby(["user_id", "genre_id"], as_index=False)["edition_id"]
            .nunique()
            .rename(columns={"edition_id": "value"})
        )
        if user_profile.empty:
            return pd.DataFrame(columns=["user_id", "edition_id", "score", "source"])
        user_profile["value"] = user_profile["value"] / user_profile.groupby("user_id")["value"].transform("sum")

        catalog_genres = dataset.catalog_df[["edition_id", "book_id"]].merge(
            dataset.book_genres_df[["book_id", "genre_id"]],
            on="book_id",
            how="inner",
        )
        catalog_genres["pop"] = catalog_genres["edition_id"].map(pop_map).fillna(0.0)
        catalog_genres = catalog_genres.sort_values(
            ["genre_id", "pop", "edition_id"], ascending=[True, False, True]
        )

        top_per_genre = max(k * 5, 200)
        genre_to_editions: dict[int, list[tuple[int, float]]] = {}
        for genre_id, group in catalog_genres.groupby("genre_id"):
            rows = group.head(top_per_genre)
            genre_to_editions[int(genre_id)] = [
                (int(edition_id), float(pop))
                for edition_id, pop in zip(rows["edition_id"].tolist(), rows["pop"].tolist())
            ]

        user_profile = user_profile[user_profile["user_id"].isin(user_ids.tolist())]
        rows: list[dict[str, int | float | str]] = []
        grouped = user_profile.groupby("user_id")
        for user_id, group in tqdm(
            grouped,
            total=user_profile["user_id"].nunique(),
            desc=f"{self.name}_users",
            leave=False,
            dynamic_ncols=True,
            disable=not (self.show_progress and sys.stdout.isatty()),
            file=sys.stdout,
        ):
            score_by_edition: dict[int, float] = {}
            for _, profile_row in group.iterrows():
                genre_id = int(profile_row["genre_id"])
                weight = float(profile_row["value"])
                for edition_id, pop in genre_to_editions.get(genre_id, []):
                    score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                        weight * (pop + self.genre_smoothing)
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
        return pd.DataFrame(rows, columns=["user_id", "edition_id", "score", "source"])
