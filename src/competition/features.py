from __future__ import annotations

import pandas as pd
from src.platform.core.dataset import Dataset


def build_features_frame(dataset: Dataset, recent_days: int) -> pd.DataFrame:
    positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])]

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

    user_genres = positives[["user_id", "edition_id"]].merge(
        dataset.catalog_df[["edition_id", "book_id"]],
        on="edition_id",
        how="inner",
    )
    user_genres = user_genres.merge(dataset.book_genres_df, on="book_id", how="inner")
    user_genre_profile = (
        user_genres.groupby(["user_id", "genre_id"], as_index=False)["edition_id"]
        .count()
        .rename(columns={"edition_id": "value"})
    )
    user_genre_profile["value"] = user_genre_profile["value"] / user_genre_profile.groupby(
        "user_id"
    )["value"].transform("sum")
    user_genre_profile["feature_type"] = "user_genre_profile"
    user_genre_profile["edition_id"] = pd.NA
    user_genre_profile["author_id"] = pd.NA

    user_authors = positives[["user_id", "edition_id"]].merge(
        dataset.catalog_df[["edition_id", "author_id"]],
        on="edition_id",
        how="inner",
    )
    user_author_profile = (
        user_authors.groupby(["user_id", "author_id"], as_index=False)["edition_id"]
        .count()
        .rename(columns={"edition_id": "value"})
    )
    user_author_profile["value"] = user_author_profile["value"] / user_author_profile.groupby(
        "user_id"
    )["value"].transform("sum")
    user_author_profile["feature_type"] = "user_author_profile"
    user_author_profile["edition_id"] = pd.NA
    user_author_profile["genre_id"] = pd.NA

    incident_start = pd.Timestamp("2025-10-01")
    incident_end = pd.Timestamp("2025-11-01")

    before_positives = positives[positives["event_ts"] < incident_start]

    user_genres_before = before_positives[["user_id", "edition_id"]].merge(
        dataset.catalog_df[["edition_id", "book_id"]],
        on="edition_id",
        how="inner",
    )
    user_genres_before = user_genres_before.merge(dataset.book_genres_df, on="book_id", how="inner")
    user_genre_profile_before = (
        user_genres_before.groupby(["user_id", "genre_id"], as_index=False)["edition_id"]
        .count()
        .rename(columns={"edition_id": "value"})
    )
    user_genre_profile_before["value"] = user_genre_profile_before["value"] / user_genre_profile_before.groupby(
        "user_id"
    )["value"].transform("sum")
    user_genre_profile_before["feature_type"] = "user_genre_profile_before"
    user_genre_profile_before["edition_id"] = pd.NA
    user_genre_profile_before["author_id"] = pd.NA

    user_authors_before = before_positives[["user_id", "edition_id"]].merge(
        dataset.catalog_df[["edition_id", "author_id"]],
        on="edition_id",
        how="inner",
    )
    user_author_profile_before = (
        user_authors_before.groupby(["user_id", "author_id"], as_index=False)["edition_id"]
        .count()
        .rename(columns={"edition_id": "value"})
    )
    user_author_profile_before["value"] = user_author_profile_before["value"] / user_author_profile_before.groupby(
        "user_id"
    )["value"].transform("sum")
    user_author_profile_before["feature_type"] = "user_author_profile_before"
    user_author_profile_before["edition_id"] = pd.NA
    user_author_profile_before["genre_id"] = pd.NA

    post_positives = positives[positives["event_ts"] >= incident_end]

    if not post_positives.empty:
        user_genres_post = post_positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "book_id"]],
            on="edition_id",
            how="inner",
        )
        user_genres_post = user_genres_post.merge(dataset.book_genres_df, on="book_id", how="inner")
        user_genre_profile_post = (
            user_genres_post.groupby(["user_id", "genre_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_genre_profile_post["value"] = user_genre_profile_post["value"] / user_genre_profile_post.groupby(
            "user_id"
        )["value"].transform("sum")
        user_genre_profile_post["feature_type"] = "user_genre_profile_post"
        user_genre_profile_post["edition_id"] = pd.NA
        user_genre_profile_post["author_id"] = pd.NA

        user_authors_post = post_positives[["user_id", "edition_id"]].merge(
            dataset.catalog_df[["edition_id", "author_id"]],
            on="edition_id",
            how="inner",
        )
        user_author_profile_post = (
            user_authors_post.groupby(["user_id", "author_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_author_profile_post["value"] = user_author_profile_post["value"] / user_author_profile_post.groupby(
            "user_id"
        )["value"].transform("sum")
        user_author_profile_post["feature_type"] = "user_author_profile_post"
        user_author_profile_post["edition_id"] = pd.NA
        user_author_profile_post["genre_id"] = pd.NA

        features_list = [
            popularity_all[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            popularity_recent[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_genre_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_author_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_genre_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_author_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_genre_profile_post[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_author_profile_post[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
        ]
    else:
        features_list = [
            popularity_all[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            popularity_recent[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_genre_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_author_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_genre_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
            user_author_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "value"]],
        ]

    return pd.concat(features_list, ignore_index=True)