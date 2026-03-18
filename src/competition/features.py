"""Feature construction entrypoint for participant solution."""

from __future__ import annotations

import pandas as pd

from src.platform.core.dataset import Dataset


POSITIVE_EVENT_TYPES = {1, 2}


def _normalize_profile(df: pd.DataFrame, group_col: str = "user_id") -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    denom = df.groupby(group_col)["value"].transform("sum").replace(0, 1.0)
    df["value"] = df["value"] / denom
    return df


def build_features_frame(dataset: Dataset, recent_days: int) -> pd.DataFrame:
    """Build baseline feature matrix consumed by candidate generators.

    This version keeps the original compact long-form contract, but makes it
    slightly more complete and stable:
    - works on unique positive pairs,
    - adds publisher/language user profiles when the catalog contains them,
    - keeps the same output schema expected by generators.
    """
    positives = (
        dataset.interactions_df[dataset.interactions_df["event_type"].isin(list(POSITIVE_EVENT_TYPES))][
            ["user_id", "edition_id", "event_ts"]
        ]
        .dropna(subset=["user_id", "edition_id"])
        .drop_duplicates(subset=["user_id", "edition_id"])
        .copy()
    )

    base_cols = ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]

    popularity_all = (
        positives.groupby("edition_id", as_index=False)["user_id"]
        .nunique()
        .rename(columns={"user_id": "value"})
    )
    popularity_all["feature_type"] = "edition_popularity_all"
    popularity_all["user_id"] = pd.NA
    popularity_all["genre_id"] = pd.NA
    popularity_all["author_id"] = pd.NA

    max_ts = positives["event_ts"].max()
    if pd.isna(max_ts):
        popularity_recent = popularity_all.iloc[0:0].copy()
    else:
        cutoff = max_ts - pd.Timedelta(days=recent_days)
        recent = positives[positives["event_ts"] >= cutoff]
        popularity_recent = (
            recent.groupby("edition_id", as_index=False)["user_id"]
            .nunique()
            .rename(columns={"user_id": "value"})
        )
        popularity_recent["feature_type"] = "edition_popularity_recent"
        popularity_recent["user_id"] = pd.NA
        popularity_recent["genre_id"] = pd.NA
        popularity_recent["author_id"] = pd.NA

    blocks: list[pd.DataFrame] = [
        popularity_all[base_cols],
        popularity_recent[base_cols] if not popularity_recent.empty else popularity_all.iloc[0:0][base_cols],
    ]

    if {"edition_id", "book_id"}.issubset(dataset.catalog_df.columns) and {"book_id", "genre_id"}.issubset(
        dataset.book_genres_df.columns
    ):
        user_genres = positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "book_id"]].drop_duplicates(),
            on="edition_id",
            how="inner",
        )
        user_genres = user_genres.merge(
            dataset.book_genres_df[["book_id", "genre_id"]].drop_duplicates(),
            on="book_id",
            how="inner",
        )
        user_genre_profile = (
            user_genres.groupby(["user_id", "genre_id"], as_index=False)["edition_id"]
            .nunique()
            .rename(columns={"edition_id": "value"})
        )
        user_genre_profile = _normalize_profile(user_genre_profile)
        user_genre_profile["feature_type"] = "user_genre_profile"
        user_genre_profile["edition_id"] = pd.NA
        user_genre_profile["author_id"] = pd.NA
        blocks.append(user_genre_profile[base_cols])

    if {"edition_id", "author_id"}.issubset(dataset.catalog_df.columns):
        user_authors = positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "author_id"]].drop_duplicates(),
            on="edition_id",
            how="inner",
        )
        user_author_profile = (
            user_authors.groupby(["user_id", "author_id"], as_index=False)["edition_id"]
            .nunique()
            .rename(columns={"edition_id": "value"})
        )
        user_author_profile = _normalize_profile(user_author_profile)
        user_author_profile["feature_type"] = "user_author_profile"
        user_author_profile["edition_id"] = pd.NA
        user_author_profile["genre_id"] = pd.NA
        blocks.append(user_author_profile[base_cols])

    if {"edition_id", "publisher_id"}.issubset(dataset.catalog_df.columns):
        user_publishers = positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "publisher_id"]].drop_duplicates(),
            on="edition_id",
            how="inner",
        )
        user_publisher_profile = (
            user_publishers.groupby(["user_id", "publisher_id"], as_index=False)["edition_id"]
            .nunique()
            .rename(columns={"edition_id": "value"})
        )
        user_publisher_profile = _normalize_profile(user_publisher_profile)
        user_publisher_profile["feature_type"] = "user_publisher_profile"
        user_publisher_profile["edition_id"] = pd.NA
        user_publisher_profile["genre_id"] = pd.NA
        user_publisher_profile["author_id"] = user_publisher_profile["publisher_id"]
        blocks.append(user_publisher_profile[base_cols])

    if {"edition_id", "language_id"}.issubset(dataset.catalog_df.columns):
        user_languages = positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "language_id"]].drop_duplicates(),
            on="edition_id",
            how="inner",
        )
        user_language_profile = (
            user_languages.groupby(["user_id", "language_id"], as_index=False)["edition_id"]
            .nunique()
            .rename(columns={"edition_id": "value"})
        )
        user_language_profile = _normalize_profile(user_language_profile)
        user_language_profile["feature_type"] = "user_language_profile"
        user_language_profile["edition_id"] = pd.NA
        user_language_profile["genre_id"] = pd.NA
        user_language_profile["author_id"] = user_language_profile["language_id"]
        blocks.append(user_language_profile[base_cols])

    return pd.concat(blocks, ignore_index=True)
