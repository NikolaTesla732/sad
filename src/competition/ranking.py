"""Ranking logic for participant solution outputs."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any
from catboost import CatBoostRanker
import numpy as np
import pandas as pd

from src.platform.core.dataset import Dataset


POSITIVE_EVENT_TYPES = {1, 2}
EPS = 1e-6


class SimpleBlendRanker:
    """Blend sources with weighted scores and enforce top-k per user.

    The ranker combines candidate sources by weighted max aggregation, filters
    already seen positives, and fills missing slots with global-popularity
    fallback to preserve a valid submission shape for every target user.
    """

    def __init__(self, source_weights: dict[str, float] | None = None) -> None:
        """Capture source-level blend multipliers from experiment config.

        Args:
            source_weights: Optional mapping from source name to multiplicative
                score weight. Missing sources default to weight 1.0.
        """
        self.source_weights = source_weights or {}

    def _apply_weights(self, candidates: pd.DataFrame) -> pd.DataFrame:
        weighted = candidates.copy()
        weighted["weight"] = weighted["source"].map(self.source_weights).fillna(1.0)
        weighted["final_score"] = pd.to_numeric(weighted["score"], errors="coerce").fillna(0.0) * pd.to_numeric(
            weighted["weight"], errors="coerce"
        ).fillna(1.0)
        return weighted

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        """Rank candidates and produce exactly top-k rows per user.

        Args:
            dataset: Runtime dataset with targets and seen-positive pairs.
            candidates: Candidate frame merged across generator sources.
            k: Required output cutoff per user.

        Returns:
            DataFrame with `user_id`, `edition_id`, `rank`, `final_score`.
        """
        if candidates.empty:
            return self._fallback_only(dataset, k)

        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(
            seen.assign(_seen=1),
            on=["user_id", "edition_id"],
            how="left",
        )
        filtered = filtered[filtered["_seen"].isna()].drop(columns=["_seen"])
        if filtered.empty:
            return self._fallback_only(dataset, k)

        filtered = self._apply_weights(filtered)
        blended = (
            filtered.groupby(["user_id", "edition_id"], as_index=False)["final_score"]
            .max()
            .sort_values(["user_id", "final_score", "edition_id"], ascending=[True, False, True])
        )

        selected = blended.groupby("user_id", group_keys=False).head(k).copy()
        selected["rank"] = selected.groupby("user_id").cumcount() + 1
        selected = selected[["user_id", "edition_id", "rank", "final_score"]]

        completed = self._apply_fallback(selected, dataset, k)
        return completed.sort_values(["user_id", "rank"]).reset_index(drop=True)

    def _fallback_only(self, dataset: Dataset, k: int) -> pd.DataFrame:
        rows: list[dict[str, int | float]] = []
        positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])]
        popularity = (
            positives.groupby("edition_id", as_index=False)["user_id"]
            .nunique()
            .rename(columns={"user_id": "pop"})
            .sort_values(["pop", "edition_id"], ascending=[False, True])
        )
        ranked_editions = popularity["edition_id"].tolist()
        seen_pairs = set(
            tuple(x)
            for x in dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates().to_numpy()
        )
        for user_id in dataset.targets_df["user_id"].tolist():
            rank = 1
            for edition_id in ranked_editions:
                if (int(user_id), int(edition_id)) in seen_pairs:
                    continue
                rows.append(
                    {
                        "user_id": int(user_id),
                        "edition_id": int(edition_id),
                        "rank": rank,
                        "final_score": 0.0,
                    }
                )
                rank += 1
                if rank > k:
                    break
        return pd.DataFrame(rows)

    def _apply_fallback(
        self,
        selected: pd.DataFrame,
        dataset: Dataset,
        k: int,
    ) -> pd.DataFrame:
        positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])]
        popularity = (
            positives.groupby("edition_id", as_index=False)["user_id"]
            .nunique()
            .rename(columns={"user_id": "pop"})
            .sort_values(["pop", "edition_id"], ascending=[False, True])
        )
        popular_editions = popularity["edition_id"].tolist()
        seen_pairs = set(
            tuple(x)
            for x in dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates().to_numpy()
        )
        chosen_pairs = set(tuple(x) for x in selected[["user_id", "edition_id"]].to_numpy())
        missing_rows: list[dict[str, int | float]] = []
        by_user_counts = selected.groupby("user_id").size().to_dict()

        for user_id in dataset.targets_df["user_id"].tolist():
            count = int(by_user_counts.get(int(user_id), 0))
            rank = count + 1
            if count >= k:
                continue
            for edition_id in popular_editions:
                pair = (int(user_id), int(edition_id))
                if pair in chosen_pairs or pair in seen_pairs:
                    continue
                missing_rows.append(
                    {
                        "user_id": int(user_id),
                        "edition_id": int(edition_id),
                        "rank": rank,
                        "final_score": 0.0,
                    }
                )
                chosen_pairs.add(pair)
                rank += 1
                if rank > k:
                    break
        if missing_rows:
            selected = pd.concat([selected, pd.DataFrame(missing_rows)], ignore_index=True)
        return selected

class SimpleModelRanker:
    """Supplementary ML ranker that scores the same candidate pool with a saved CatBoostRanker."""

    def __init__(self, model_dir: str = "artifacts/models", source_weights: dict[str, float] | None = None) -> None:
        self.model_dir = Path(model_dir)
        self.source_weights = source_weights or {}

        feature_cols_path = self._feature_cols_path()
        with open(feature_cols_path, "rb" if feature_cols_path.suffix == ".pkl" else "r",
                  encoding=None if feature_cols_path.suffix == ".pkl" else "utf-8") as f:
            if feature_cols_path.suffix == ".pkl":
                self.feature_cols = list(pickle.load(f))
            else:
                self.feature_cols = list(json.load(f))

        self.model = CatBoostRanker()
        self.model.load_model(str(self.model_dir / "cb_ranker.cbm"))

    def _feature_cols_path(self) -> Path:
        pkl_path = self.model_dir / "feature_cols.pkl"
        json_path = self.model_dir / "feature_cols.json"
        if pkl_path.exists():
            return pkl_path
        if json_path.exists():
            return json_path
        raise FileNotFoundError(f"feature_cols.pkl/json not found in {self.model_dir}")

    def _filter_seen(self, dataset: Dataset, candidates: pd.DataFrame) -> pd.DataFrame:
        if candidates.empty:
            return candidates.copy()
        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(
            seen.assign(_seen=1),
            on=["user_id", "edition_id"],
            how="left",
        )
        return filtered[filtered["_seen"].isna()].drop(columns=["_seen"])

    def _build_features(self, dataset: Dataset, candidates: pd.DataFrame) -> pd.DataFrame:
        if candidates.empty:
            return pd.DataFrame(columns=["user_id", "edition_id"] + self.feature_cols)

        pair_df = candidates[["user_id", "edition_id"]].drop_duplicates().copy()

        src = candidates.copy()
        src["score"] = pd.to_numeric(src["score"], errors="coerce").fillna(0.0)

        if "rank_in_source" not in src.columns:
            src["rank_in_source"] = src.groupby(["user_id", "source"])["score"].rank(
                method="first", ascending=False
            )
        src["rank_in_source"] = pd.to_numeric(src["rank_in_source"], errors="coerce").fillna(0.0)
        src["rrf"] = 1.0 / (60.0 + src["rank_in_source"].astype(float))

        score_pivot = src.pivot_table(
            index=["user_id", "edition_id"],
            columns="source",
            values="score",
            aggfunc="max",
            fill_value=0.0,
        )
        if not score_pivot.empty:
            score_pivot.columns = [f"src_score__{c}" for c in score_pivot.columns]

        rrf_pivot = src.pivot_table(
            index=["user_id", "edition_id"],
            columns="source",
            values="rrf",
            aggfunc="max",
            fill_value=0.0,
        )
        if not rrf_pivot.empty:
            rrf_pivot.columns = [f"src_rrf__{c}" for c in rrf_pivot.columns]

        agg_source = src.groupby(["user_id", "edition_id"]).agg(
            source_count=("source", "nunique"),
            source_score_sum=("score", "sum"),
            source_score_max=("score", "max"),
            source_rrf_sum=("rrf", "sum"),
        ).reset_index()

        features = pair_df.merge(agg_source, on=["user_id", "edition_id"], how="left")

        if not score_pivot.empty:
            features = features.merge(score_pivot.reset_index(), on=["user_id", "edition_id"], how="left")
        if not rrf_pivot.empty:
            features = features.merge(rrf_pivot.reset_index(), on=["user_id", "edition_id"], how="left")

        catalog_cols = [
            c for c in
            ["edition_id", "author_id", "publication_year", "age_restriction", "language_id", "publisher_id"]
            if c in dataset.catalog_df.columns
        ]
        if "edition_id" in catalog_cols:
            features = features.merge(
                dataset.catalog_df[catalog_cols].drop_duplicates("edition_id"),
                on="edition_id",
                how="left",
            )

        positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])].copy()

        user_stats = positives.groupby("user_id").agg(
            user_n_interactions=("edition_id", "nunique")
        ).reset_index()
        features = features.merge(user_stats, on="user_id", how="left")

        item_stats = positives.groupby("edition_id").agg(
            edition_n_interactions=("user_id", "nunique")
        ).reset_index()
        features = features.merge(item_stats, on="edition_id", how="left")

        if {"edition_id", "author_id"}.issubset(dataset.catalog_df.columns):
            user_author_pref = (
                positives[["user_id", "edition_id"]]
                    .drop_duplicates()
                    .merge(dataset.catalog_df[["edition_id", "author_id"]].drop_duplicates(), on="edition_id",
                           how="left")
                    .dropna(subset=["author_id"])
                    .groupby(["user_id", "author_id"])["edition_id"]
                    .nunique()
                    .reset_index()
                    .rename(columns={"edition_id": "author_match"})
            )
            features = features.merge(user_author_pref, on=["user_id", "author_id"], how="left")

        if {"edition_id", "book_id"}.issubset(dataset.catalog_df.columns) and {"book_id", "genre_id"}.issubset(
                dataset.book_genres_df.columns
        ):
            edition_to_book = dataset.catalog_df[["edition_id", "book_id"]].drop_duplicates()

            user_books = (
                positives[["user_id", "edition_id"]]
                    .drop_duplicates()
                    .merge(edition_to_book, on="edition_id", how="left")
                    .merge(dataset.book_genres_df[["book_id", "genre_id"]].drop_duplicates(), on="book_id",
                           how="left")
                    .dropna(subset=["genre_id"])
            )
            user_genre_pref = user_books.groupby(["user_id", "genre_id"]).size().reset_index(name="cnt")

            cand_books = (
                pair_df.merge(edition_to_book, on="edition_id", how="left")
                    .merge(dataset.book_genres_df[["book_id", "genre_id"]].drop_duplicates(), on="book_id",
                           how="left")
                    .dropna(subset=["genre_id"])
            )

            if not user_genre_pref.empty and not cand_books.empty:
                genre_match = (
                    cand_books.merge(user_genre_pref, on=["user_id", "genre_id"], how="left")
                        .groupby(["user_id", "edition_id"], as_index=False)["cnt"]
                        .sum()
                        .rename(columns={"cnt": "genre_match"})
                )
                features = features.merge(genre_match, on=["user_id", "edition_id"], how="left")

        features = features.fillna(0.0)

        for col in self.feature_cols:
            if col not in features.columns:
                features[col] = 0.0

        return features[["user_id", "edition_id"] + self.feature_cols].copy()

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        pred = self.model.predict(X)
        return np.asarray(pred).reshape(-1).astype(float)

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        if candidates.empty:
            return SimpleBlendRanker(self.source_weights)._fallback_only(dataset, k)

        filtered = self._filter_seen(dataset, candidates)
        if filtered.empty:
            return SimpleBlendRanker(self.source_weights)._fallback_only(dataset, k)

        features = self._build_features(dataset, filtered)
        scores = self._score(features[self.feature_cols])

        scored = features[["user_id", "edition_id"]].copy()
        scored["final_score"] = scores

        ranked = (
            scored.groupby(["user_id", "edition_id"], as_index=False)["final_score"]
                .max()
                .sort_values(["user_id", "final_score", "edition_id"], ascending=[True, False, True])
        )
        selected = ranked.groupby("user_id", group_keys=False).head(k).copy()
        selected["rank"] = selected.groupby("user_id").cumcount() + 1
        selected = selected[["user_id", "edition_id", "rank", "final_score"]]

        return SimpleBlendRanker(self.source_weights)._apply_fallback(selected, dataset, k).sort_values(
            ["user_id", "rank"]
        ).reset_index(drop=True)

def _resolve_model_dir(model_dir: str | Path) -> Path:
    candidates = [
        Path(model_dir),
        Path("simple_catboost_ranker_artifacts"),
        Path("artifacts/models"),
    ]
    for path in candidates:
        if path.exists() and (
            (path / "cb_ranker.cbm").exists()
            and ((path / "feature_cols.pkl").exists() or (path / "feature_cols.json").exists())
        ):
            return path
    return Path(model_dir)
def _has_simple_ranker_artifacts(model_dir: str | Path) -> bool:
    model_dir = _resolve_model_dir(model_dir)
    model_ok = (model_dir / "cb_ranker.cbm").exists()
    feature_ok = (model_dir / "feature_cols.pkl").exists() or (model_dir / "feature_cols.json").exists()
    return model_ok and feature_ok

def rank_predictions(
    dataset: Dataset,
    candidates: pd.DataFrame,
    source_weights: dict[str, float],
    k: int,
    model_dir: str = "artifacts/models",
) -> pd.DataFrame:
    """Rank candidate set using configured blend strategy.

    The original file architecture is preserved:
    - `SimpleBlendRanker` remains the baseline path;
    - `rank_predictions(...)` stays the public entrypoint.

    Supplement:
    - if CatBoostRanker artifacts are found, use `SimpleModelRanker`;
    - otherwise fall back to the original `SimpleBlendRanker`.
    """
    cast_weights = {key: float(value) for key, value in source_weights.items()}

    resolved_model_dir = _resolve_model_dir(model_dir)

    print(f"[rank_predictions] requested_model_dir={model_dir}")
    print(f"[rank_predictions] resolved_model_dir={resolved_model_dir}")
    print(f"[rank_predictions] candidates_rows={len(candidates)}")
    print(f"[rank_predictions] target_users={dataset.targets_df['user_id'].nunique()}")

    if _has_simple_ranker_artifacts(resolved_model_dir):
        print("[rank_predictions] Detected CatBoostRanker artifacts -> trying SimpleModelRanker")
        try:
            ranker = SimpleModelRanker(
                model_dir=str(resolved_model_dir),
                source_weights=cast_weights,
            )
            print("[rank_predictions] Using ranker: SimpleModelRanker")
            return ranker.rank(dataset=dataset, candidates=candidates, k=int(k))
        except Exception as e:
            print(f"[rank_predictions] SimpleModelRanker failed: {type(e).__name__}: {e}")
            print("[rank_predictions] Falling back to SimpleBlendRanker")
    else:
        print("[rank_predictions] No ML artifacts found -> using SimpleBlendRanker")

    ranker = SimpleBlendRanker(source_weights=cast_weights)
    print("[rank_predictions] Using ranker: SimpleBlendRanker")
    return ranker.rank(dataset=dataset, candidates=candidates, k=int(k))