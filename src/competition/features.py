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
    popularity_all["publisher_id"] = pd.NA
    popularity_all["language_id"] = pd.NA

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
    popularity_recent["publisher_id"] = pd.NA
    popularity_recent["language_id"] = pd.NA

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
    user_genre_profile["publisher_id"] = pd.NA
    user_genre_profile["language_id"] = pd.NA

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
    user_author_profile["publisher_id"] = pd.NA
    user_author_profile["language_id"] = pd.NA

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
    user_genre_profile_before["publisher_id"] = pd.NA
    user_genre_profile_before["language_id"] = pd.NA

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
    user_author_profile_before["publisher_id"] = pd.NA
    user_author_profile_before["language_id"] = pd.NA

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
        user_genre_profile_post["publisher_id"] = pd.NA
        user_genre_profile_post["language_id"] = pd.NA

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
        user_author_profile_post["publisher_id"] = pd.NA
        user_author_profile_post["language_id"] = pd.NA

        user_publishers = before_positives[["user_id", "edition_id"]].drop_duplicates().merge(
            dataset.catalog_df[["edition_id", "publisher_id"]],
            on="edition_id",
            how="inner",
        )
        user_publisher_profile = (
            user_publishers.groupby(["user_id", "publisher_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_publisher_profile["value"] = user_publisher_profile["value"] / user_publisher_profile.groupby(
            "user_id"
        )["value"].transform("sum")
        user_publisher_profile["feature_type"] = "user_publisher_profile"
        user_publisher_profile["edition_id"] = pd.NA
        user_publisher_profile["genre_id"] = pd.NA
        user_publisher_profile["author_id"] = pd.NA
        user_publisher_profile["language_id"] = pd.NA

        user_languages = before_positives[["user_id", "edition_id"]].drop_duplicates().merge(
            dataset.catalog_df[["edition_id", "language_id"]],
            on="edition_id",
            how="inner",
        )
        user_language_profile = (
            user_languages.groupby(["user_id", "language_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_language_profile["value"] = user_language_profile["value"] / user_language_profile.groupby(
            "user_id"
        )["value"].transform("sum")
        user_language_profile["feature_type"] = "user_language_profile"
        user_language_profile["edition_id"] = pd.NA
        user_language_profile["genre_id"] = pd.NA
        user_language_profile["author_id"] = pd.NA
        user_language_profile["publisher_id"] = pd.NA

        features_list = [
            popularity_all[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            popularity_recent[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_genre_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_author_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_genre_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_author_profile_before[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_genre_profile_post[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_author_profile_post[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_publisher_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
            user_language_profile[["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id", "value"]],
        ]
    else:
        user_publishers = before_positives[["user_id", "edition_id"]].drop_duplicates().merge(
            dataset.catalog_df[["edition_id", "publisher_id"]],
            on="edition_id",
            how="inner",
        )
        user_publisher_profile = (
            user_publishers.groupby(["user_id", "publisher_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_publisher_profile["value"] = user_publisher_profile["value"] / user_publisher_profile.groupby(
            "user_id"
        )["value"].transform("sum")
        user_publisher_profile["feature_type"] = "user_publisher_profile"
        user_publisher_profile["edition_id"] = pd.NA
        user_publisher_profile["genre_id"] = pd.NA
        user_publisher_profile["author_id"] = pd.NA
        user_publisher_profile["language_id"] = pd.NA

        user_languages = before_positives[["user_id", "edition_id"]].drop_duplicates().merge(
            dataset.catalog_df[["edition_id", "language_id"]],
            on="edition_id",
            how="inner",
        )
        user_language_profile = (
            user_languages.groupby(["user_id", "language_id"], as_index=False)["edition_id"]
            .count()
            .rename(columns={"edition_id": "value"})
        )
        user_language_profile["value"] = user_language_profile["value"] / user_language_profile.groupby(
            "user_id"
        )["value"].transform("sum")
        user_language_profile["feature_type"] = "user_language_profile"
        user_language_profile["edition_id"] = pd.NA
        user_language_profile["genre_id"] = pd.NA
        user_language_profile["author_id"] = pd.NA
        user_language_profile["publisher_id"] = pd.NA
        # === 6. Агрегаты по пользователям (для ML-ранкера) ===
        user_agg = before_positives.groupby("user_id").agg(
            u_n_interactions=("edition_id", "nunique"),
            u_n_read=("event_type", lambda x: (x == 2).sum()),
            u_n_wishlist=("event_type", lambda x: (x == 1).sum()),
        ).reset_index()
        user_agg["u_read_share"] = user_agg["u_n_read"] / (user_agg["u_n_interactions"] + 1e-6)

        user_agg_features = pd.DataFrame({
            "feature_type": ["user_n_interactions", "user_n_read", "user_n_wishlist", "user_read_share"],
            "user_id": [user_agg["user_id"].tolist()] * 4,
            "edition_id": [pd.NA] * len(user_agg),
            "genre_id": [pd.NA] * len(user_agg),
            "author_id": [pd.NA] * len(user_agg),
            "publisher_id": [pd.NA] * len(user_agg),
            "language_id": [pd.NA] * len(user_agg),
            "value": [
                user_agg["u_n_interactions"].tolist(),
                user_agg["u_n_read"].tolist(),
                user_agg["u_n_wishlist"].tolist(),
                user_agg["u_read_share"].tolist(),
            ],
        })
        user_agg_features = user_agg_features.explode(["user_id", "value"])
        user_agg_features["user_id"] = user_agg_features["user_id"].astype("Int64")
        user_agg_features["value"] = user_agg_features["value"].astype(float)

        # === 7. Агрегаты по изданиям (для ML-ранкера) ===
        edition_agg = before_positives.groupby("edition_id").agg(
            e_n_interactions=("user_id", "nunique"),
            e_n_read=("event_type", lambda x: (x == 2).sum()),
            e_n_wishlist=("event_type", lambda x: (x == 1).sum()),
        ).reset_index()
        edition_agg["e_read_rate"] = edition_agg["e_n_read"] / (edition_agg["e_n_interactions"] + 1e-6)
        edition_agg["e_wishlist_rate"] = edition_agg["e_n_wishlist"] / (edition_agg["e_n_interactions"] + 1e-6)

        edition_agg_features = pd.DataFrame({
            "feature_type": ["edition_n_interactions", "edition_n_read", "edition_n_wishlist",
                             "edition_read_rate", "edition_wishlist_rate"],
            "user_id": [pd.NA] * len(edition_agg),
            "edition_id": [edition_agg["edition_id"].tolist()] * 5,
            "genre_id": [pd.NA] * len(edition_agg),
            "author_id": [pd.NA] * len(edition_agg),
            "publisher_id": [pd.NA] * len(edition_agg),
            "language_id": [pd.NA] * len(edition_agg),
            "value": [
                edition_agg["e_n_interactions"].tolist(),
                edition_agg["e_n_read"].tolist(),
                edition_agg["e_n_wishlist"].tolist(),
                edition_agg["e_read_rate"].tolist(),
                edition_agg["e_wishlist_rate"].tolist(),
            ],
        })
        edition_agg_features = edition_agg_features.explode(["edition_id", "value"])
        edition_agg_features["edition_id"] = edition_agg_features["edition_id"].astype("Int64")
        edition_agg_features["value"] = edition_agg_features["value"].astype(float)

        # === 8. Популярность за последний год (для ML-ранкера) ===
        before_with_year = before_positives.copy()
        before_with_year["year"] = before_with_year["event_ts"].dt.year
        last_year = before_with_year["year"].max()

        edition_pop_last_year = (
            before_with_year[before_with_year["year"] == last_year]
                .groupby("edition_id")["user_id"]
                .nunique()
                .reset_index()
                .rename(columns={"user_id": "value"})
        )
        edition_pop_last_year["feature_type"] = "edition_popularity_last_year"
        edition_pop_last_year["user_id"] = pd.NA
        edition_pop_last_year["genre_id"] = pd.NA
        edition_pop_last_year["author_id"] = pd.NA
        edition_pop_last_year["publisher_id"] = pd.NA
        edition_pop_last_year["language_id"] = pd.NA
        features_list = [
            popularity_all[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            popularity_recent[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_genre_profile[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_author_profile[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_genre_profile_before[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_author_profile_before[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_genre_profile_post[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_author_profile_post[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_publisher_profile[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_language_profile[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            user_agg_features[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            edition_agg_features[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
            edition_pop_last_year[
                ["feature_type", "user_id", "edition_id", "genre_id", "author_id", "publisher_id", "language_id",
                 "value"]],
        ]

    return pd.concat(features_list, ignore_index=True)