from __future__ import annotations

from typing import Iterable

import pandas as pd

from src.platform.core.dataset import Dataset

POSITIVE_EVENT_TYPES = (1, 2)
INCIDENT_START = pd.Timestamp("2025-10-01")
INCIDENT_END = pd.Timestamp("2025-11-01")
FEATURE_COLUMNS = [
    "feature_type",
    "user_id",
    "edition_id",
    "genre_id",
    "author_id",
    "publisher_id",
    "language_id",
    "value",
]
ID_COLUMNS = [
    "user_id",
    "edition_id",
    "genre_id",
    "author_id",
    "publisher_id",
    "language_id",
]


def _empty_features() -> pd.DataFrame:
    return pd.DataFrame(columns=FEATURE_COLUMNS)


def _ensure_feature_schema(frame: pd.DataFrame) -> pd.DataFrame:
    df = frame.copy()
    for col in FEATURE_COLUMNS:
        if col not in df.columns:
            if col == "value":
                df[col] = pd.Series(dtype="float64")
            elif col == "feature_type":
                df[col] = pd.Series(dtype="object")
            else:
                df[col] = pd.Series(dtype="Int64")
    df = df[FEATURE_COLUMNS]
    for col in ID_COLUMNS:
        df[col] = df[col].astype("Int64")
    if "feature_type" in df.columns:
        df["feature_type"] = df["feature_type"].astype("object")
    if "value" in df.columns:
        df["value"] = pd.to_numeric(df["value"], errors="coerce").astype("float64")
    return df


def _feature_from_values(
    df: pd.DataFrame,
    *,
    feature_type: str,
    value_col: str,
    entity_cols: Iterable[str],
) -> pd.DataFrame:
    if df.empty:
        return _empty_features()

    out = df[list(entity_cols) + [value_col]].copy()
    out = out.rename(columns={value_col: "value"})
    out["feature_type"] = feature_type
    for col in ID_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return _ensure_feature_schema(out)


def _normalized_user_profile(
    pairs: pd.DataFrame,
    right_df: pd.DataFrame,
    *,
    on: str,
    feature_type: str,
) -> pd.DataFrame:
    if pairs.empty or right_df.empty:
        return _empty_features()

    merged = pairs.merge(right_df.drop_duplicates(), on="edition_id", how="inner")
    if merged.empty or on not in merged.columns:
        return _empty_features()

    profile = (
        merged.groupby(["user_id", on], as_index=False)["edition_id"]
        .nunique()
        .rename(columns={"edition_id": "value"})
    )
    if profile.empty:
        return _empty_features()

    denom = profile.groupby("user_id")["value"].transform("sum")
    profile["value"] = profile["value"] / denom.where(denom > 0, 1.0)
    return _feature_from_values(profile, feature_type=feature_type, value_col="value", entity_cols=["user_id", on])


def _build_aggregate_features(base_events: pd.DataFrame) -> list[pd.DataFrame]:
    if base_events.empty:
        return [_empty_features(), _empty_features(), _empty_features()]

    dedup_all = base_events[["user_id", "edition_id"]].drop_duplicates()
    dedup_read = base_events[base_events["event_type"] == 2][["user_id", "edition_id"]].drop_duplicates()
    dedup_wishlist = base_events[base_events["event_type"] == 1][["user_id", "edition_id"]].drop_duplicates()

    user_all = dedup_all.groupby("user_id")["edition_id"].nunique().rename("user_n_interactions")
    user_read = dedup_read.groupby("user_id")["edition_id"].nunique().rename("user_n_read")
    user_wishlist = dedup_wishlist.groupby("user_id")["edition_id"].nunique().rename("user_n_wishlist")
    user_agg = pd.concat([user_all, user_read, user_wishlist], axis=1).fillna(0.0).reset_index()
    user_agg["user_read_share"] = user_agg["user_n_read"] / user_agg["user_n_interactions"].clip(lower=1.0)

    edition_all = dedup_all.groupby("edition_id")["user_id"].nunique().rename("edition_n_interactions")
    edition_read = dedup_read.groupby("edition_id")["user_id"].nunique().rename("edition_n_read")
    edition_wishlist = dedup_wishlist.groupby("edition_id")["user_id"].nunique().rename("edition_n_wishlist")
    edition_agg = pd.concat([edition_all, edition_read, edition_wishlist], axis=1).fillna(0.0).reset_index()
    edition_agg["edition_read_rate"] = edition_agg["edition_n_read"] / edition_agg["edition_n_interactions"].clip(lower=1.0)
    edition_agg["edition_wishlist_rate"] = edition_agg["edition_n_wishlist"] / edition_agg["edition_n_interactions"].clip(lower=1.0)

    if base_events["event_ts"].notna().any():
        last_year = int(base_events["event_ts"].dt.year.max())
        last_year_events = base_events[base_events["event_ts"].dt.year == last_year]
        edition_pop_last_year = (
            last_year_events.groupby("edition_id", as_index=False)["user_id"]
            .nunique()
            .rename(columns={"user_id": "value"})
        )
        pop_last_year_feature = _feature_from_values(
            edition_pop_last_year,
            feature_type="edition_popularity_last_year",
            value_col="value",
            entity_cols=["edition_id"],
        )
    else:
        pop_last_year_feature = _empty_features()

    user_feature_frames = [
        _feature_from_values(user_agg, feature_type="user_n_interactions", value_col="user_n_interactions", entity_cols=["user_id"]),
        _feature_from_values(user_agg, feature_type="user_n_read", value_col="user_n_read", entity_cols=["user_id"]),
        _feature_from_values(user_agg, feature_type="user_n_wishlist", value_col="user_n_wishlist", entity_cols=["user_id"]),
        _feature_from_values(user_agg, feature_type="user_read_share", value_col="user_read_share", entity_cols=["user_id"]),
    ]
    edition_feature_frames = [
        _feature_from_values(edition_agg, feature_type="edition_n_interactions", value_col="edition_n_interactions", entity_cols=["edition_id"]),
        _feature_from_values(edition_agg, feature_type="edition_n_read", value_col="edition_n_read", entity_cols=["edition_id"]),
        _feature_from_values(edition_agg, feature_type="edition_n_wishlist", value_col="edition_n_wishlist", entity_cols=["edition_id"]),
        _feature_from_values(edition_agg, feature_type="edition_read_rate", value_col="edition_read_rate", entity_cols=["edition_id"]),
        _feature_from_values(edition_agg, feature_type="edition_wishlist_rate", value_col="edition_wishlist_rate", entity_cols=["edition_id"]),
    ]
    return user_feature_frames + edition_feature_frames + [pop_last_year_feature]


def build_features_frame(dataset: Dataset, recent_days: int) -> pd.DataFrame:
    positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin(POSITIVE_EVENT_TYPES)].copy()
    if positives.empty:
        return _empty_features()

    positives = positives.sort_values(["user_id", "edition_id", "event_ts"])
    unique_pairs = positives[["user_id", "edition_id"]].drop_duplicates()

    catalog_book_genres = dataset.catalog_df[["edition_id", "book_id"]].drop_duplicates().merge(
        dataset.book_genres_df[["book_id", "genre_id"]].drop_duplicates(),
        on="book_id",
        how="inner",
    )
    catalog_authors = dataset.catalog_df[["edition_id", "author_id"]].drop_duplicates()
    catalog_publishers = dataset.catalog_df[["edition_id", "publisher_id"]].drop_duplicates()
    catalog_languages = dataset.catalog_df[["edition_id", "language_id"]].drop_duplicates()

    max_ts = positives["event_ts"].max()
    cutoff = max_ts - pd.Timedelta(days=int(recent_days))
    recent_events = positives[positives["event_ts"] >= cutoff]

    popularity_all = (
        positives.groupby("edition_id", as_index=False)["user_id"]
        .nunique()
        .rename(columns={"user_id": "value"})
    )
    popularity_recent = (
        recent_events.groupby("edition_id", as_index=False)["user_id"]
        .nunique()
        .rename(columns={"user_id": "value"})
    )

    before_events = positives[positives["event_ts"] < INCIDENT_START].copy()
    post_events = positives[positives["event_ts"] >= INCIDENT_END].copy()
    before_pairs = before_events[["user_id", "edition_id"]].drop_duplicates()
    post_pairs = post_events[["user_id", "edition_id"]].drop_duplicates()

    profile_base_events = before_events if not before_events.empty else positives
    profile_base_pairs = before_pairs if not before_pairs.empty else unique_pairs

    feature_frames = [
        _feature_from_values(popularity_all, feature_type="edition_popularity_all", value_col="value", entity_cols=["edition_id"]),
        _feature_from_values(popularity_recent, feature_type="edition_popularity_recent", value_col="value", entity_cols=["edition_id"]),
        _normalized_user_profile(unique_pairs, catalog_book_genres[["edition_id", "genre_id"]], on="genre_id", feature_type="user_genre_profile"),
        _normalized_user_profile(unique_pairs, catalog_authors, on="author_id", feature_type="user_author_profile"),
        _normalized_user_profile(before_pairs, catalog_book_genres[["edition_id", "genre_id"]], on="genre_id", feature_type="user_genre_profile_before"),
        _normalized_user_profile(before_pairs, catalog_authors, on="author_id", feature_type="user_author_profile_before"),
        _normalized_user_profile(post_pairs, catalog_book_genres[["edition_id", "genre_id"]], on="genre_id", feature_type="user_genre_profile_post"),
        _normalized_user_profile(post_pairs, catalog_authors, on="author_id", feature_type="user_author_profile_post"),
        _normalized_user_profile(profile_base_pairs, catalog_publishers, on="publisher_id", feature_type="user_publisher_profile"),
        _normalized_user_profile(profile_base_pairs, catalog_languages, on="language_id", feature_type="user_language_profile"),
    ]

    feature_frames.extend(_build_aggregate_features(profile_base_events))

    result = pd.concat(feature_frames, ignore_index=True)
    result = _ensure_feature_schema(result)
    result = result.dropna(subset=["feature_type", "value"]).reset_index(drop=True)
    return result
