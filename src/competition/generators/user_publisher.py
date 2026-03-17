from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.platform.core.dataset import Dataset


class UserPublisherGenerator:
    name = "user_publisher"

    def __init__(
        self,
        publisher_smoothing: float = 1.0,
        show_progress: bool = False,
    ) -> None:
        self.publisher_smoothing = publisher_smoothing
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

        user_profile = features[features["feature_type"] == "user_publisher_profile"][
            ["user_id", "publisher_id", "value"]
        ].copy()

        if user_profile.empty:
            return pd.DataFrame(columns=["user_id", "edition_id", "score", "source"])

        edition_pop = features[features["feature_type"] == "edition_popularity_all"][
            ["edition_id", "value"]
        ].copy()

        pop_map = {
            int(row["edition_id"]): float(row["value"])
            for row in edition_pop.to_dict(orient="records")
        }

        publisher_to_edition = dataset.catalog_df[["edition_id", "publisher_id"]].copy()
        publisher_to_edition["pop"] = publisher_to_edition["edition_id"].map(pop_map).fillna(0.0)
        publisher_to_edition = publisher_to_edition.sort_values(
            ["publisher_id", "pop", "edition_id"], ascending=[True, False, True]
        )
        top_per_publisher = max(k * 5, 200)
        publisher_to_editions: dict[int, list[tuple[int, float]]] = {}
        for publisher_id, group in publisher_to_edition.groupby("publisher_id"):
            rows = group.head(top_per_publisher)
            publisher_to_editions[int(publisher_id)] = [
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
                publisher_id = int(profile_row["publisher_id"])
                weight = float(profile_row["value"])
                for edition_id, pop in publisher_to_editions.get(publisher_id, []):
                    score_by_edition[edition_id] = score_by_edition.get(edition_id, 0.0) + (
                        weight * (pop + self.publisher_smoothing)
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