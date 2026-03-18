"""Ranking logic for participant solution outputs."""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception:  # pragma: no cover - optional dependency at runtime
    xgb = None

try:
    from catboost import CatBoostClassifier, CatBoostRanker
except Exception:  # pragma: no cover - optional dependency at runtime
    CatBoostClassifier = None
    CatBoostRanker = None

from src.competition.features import build_features_frame
from src.platform.core.dataset import Dataset

POSITIVE_EVENT_TYPES = (1, 2)
DEFAULT_RRF_K = 60.0


def _prepare_candidates(candidates: pd.DataFrame) -> pd.DataFrame:
    required = ["user_id", "edition_id", "score", "source"]
    if candidates.empty:
        return pd.DataFrame(columns=required)

    df = candidates.copy()
    for col in required:
        if col not in df.columns:
            if col == "score":
                df[col] = 0.0
            elif col == "source":
                df[col] = "unknown"
            else:
                raise ValueError(f"Candidates must contain column '{col}'")

    df = df[required].copy()
    df["user_id"] = pd.to_numeric(df["user_id"], errors="coerce").astype("int64")
    df["edition_id"] = pd.to_numeric(df["edition_id"], errors="coerce").astype("int64")
    df["score"] = pd.to_numeric(df["score"], errors="coerce").fillna(0.0).astype(float)
    df["source"] = df["source"].fillna("unknown").astype(str)
    return df.drop_duplicates(["user_id", "edition_id", "source", "score"]).reset_index(drop=True)


def _source_score_features(candidates: pd.DataFrame, source_weights: dict[str, float]) -> pd.DataFrame:
    df = _prepare_candidates(candidates)
    if df.empty:
        return df

    df["source_weight"] = df["source"].map(source_weights).fillna(1.0).astype(float)
    df = df.sort_values(["user_id", "source", "score", "edition_id"], ascending=[True, True, False, True]).reset_index(drop=True)
    df["source_rank"] = df.groupby(["user_id", "source"]).cumcount() + 1
    df["rrf_score"] = df["source_weight"] / (DEFAULT_RRF_K + df["source_rank"])

    group_keys = ["user_id", "source"]
    score_min = df.groupby(group_keys)["score"].transform("min")
    score_max = df.groupby(group_keys)["score"].transform("max")
    denom = (score_max - score_min).replace(0.0, np.nan)
    df["score_norm"] = ((df["score"] - score_min) / denom).fillna(1.0)
    df["weighted_score_norm"] = df["score_norm"] * df["source_weight"]
    return df


class SimpleBlendRanker:
    """Blend sources with reciprocal-rank fusion and stable top-k selection."""

    def __init__(self, source_weights: dict[str, float] | None = None) -> None:
        self.source_weights = {str(k): float(v) for k, v in (source_weights or {}).items()}

    def _aggregate_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        scored = _source_score_features(candidates, self.source_weights)
        if scored.empty:
            return pd.DataFrame(columns=["user_id", "edition_id", "final_score"])

        blended = (
            scored.groupby(["user_id", "edition_id"], as_index=False)
            .agg(
                rrf_sum=("rrf_score", "sum"),
                norm_sum=("weighted_score_norm", "sum"),
                raw_max=("score", "max"),
                support_count=("source", "nunique"),
                source_weight_sum=("source_weight", "sum"),
            )
        )
        blended["final_score"] = (
            blended["rrf_sum"]
            + 0.20 * blended["norm_sum"]
            + 0.03 * blended["support_count"]
            + 0.01 * blended["source_weight_sum"]
            + 1e-9 * blended["raw_max"]
        )
        return blended[["user_id", "edition_id", "final_score"]].sort_values(
            ["user_id", "final_score", "edition_id"],
            ascending=[True, False, True],
        )

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        candidates = _prepare_candidates(candidates)
        if candidates.empty:
            return self._fallback_only(dataset, k)

        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(seen.assign(_seen=1), on=["user_id", "edition_id"], how="left")
        filtered = filtered[filtered["_seen"].isna()].drop(columns=["_seen"])
        if filtered.empty:
            return self._fallback_only(dataset, k)

        blended = self._aggregate_candidates(filtered)
        selected = blended.groupby("user_id", group_keys=False).head(k).copy()
        selected["rank"] = selected.groupby("user_id").cumcount() + 1
        selected = selected[["user_id", "edition_id", "rank", "final_score"]]
        selected = self._apply_fallback(selected, dataset, k)
        return selected.sort_values(["user_id", "rank", "edition_id"]).reset_index(drop=True)

    def _fallback_candidates(self, dataset: Dataset) -> list[int]:
        positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin(POSITIVE_EVENT_TYPES)]
        popularity = (
            positives.groupby("edition_id", as_index=False)["user_id"]
            .nunique()
            .rename(columns={"user_id": "pop"})
            .sort_values(["pop", "edition_id"], ascending=[False, True])
        )
        return popularity["edition_id"].astype(int).tolist()

    def _fallback_only(self, dataset: Dataset, k: int) -> pd.DataFrame:
        ranked_editions = self._fallback_candidates(dataset)
        seen_pairs = set(
            dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates().itertuples(index=False, name=None)
        )
        rows: list[dict[str, Any]] = []
        for user_id in dataset.targets_df["user_id"].astype(int).tolist():
            rank = 1
            for edition_id in ranked_editions:
                pair = (int(user_id), int(edition_id))
                if pair in seen_pairs:
                    continue
                rows.append(
                    {
                        "user_id": int(user_id),
                        "edition_id": int(edition_id),
                        "rank": int(rank),
                        "final_score": 0.0,
                    }
                )
                rank += 1
                if rank > k:
                    break
        return pd.DataFrame(rows, columns=["user_id", "edition_id", "rank", "final_score"])

    def _apply_fallback(self, selected: pd.DataFrame, dataset: Dataset, k: int) -> pd.DataFrame:
        selected = selected.copy()
        target_users = dataset.targets_df[["user_id"]].drop_duplicates().astype({"user_id": "int64"})
        selected_users = set(selected["user_id"].astype(int).tolist()) if not selected.empty else set()
        missing_users = target_users[~target_users["user_id"].isin(selected_users)]
        if not missing_users.empty:
            selected = pd.concat([
                selected,
                missing_users.assign(edition_id=pd.NA, rank=pd.NA, final_score=pd.NA).iloc[0:0],
            ], ignore_index=True)

        ranked_editions = self._fallback_candidates(dataset)
        seen_pairs = set(
            dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates().itertuples(index=False, name=None)
        )
        chosen_pairs = set(
            selected[["user_id", "edition_id"]]
            .dropna(subset=["edition_id"])
            .astype({"user_id": "int64", "edition_id": "int64"})
            .itertuples(index=False, name=None)
        )
        by_user_counts = selected.groupby("user_id")["edition_id"].count().to_dict()
        rows: list[dict[str, Any]] = []

        for user_id in target_users["user_id"].astype(int).tolist():
            count = int(by_user_counts.get(int(user_id), 0))
            if count >= k:
                continue
            rank = count + 1
            for edition_id in ranked_editions:
                pair = (int(user_id), int(edition_id))
                if pair in seen_pairs or pair in chosen_pairs:
                    continue
                rows.append(
                    {
                        "user_id": int(user_id),
                        "edition_id": int(edition_id),
                        "rank": int(rank),
                        "final_score": 0.0,
                    }
                )
                chosen_pairs.add(pair)
                rank += 1
                if rank > k:
                    break

        if rows:
            selected = pd.concat([selected, pd.DataFrame(rows)], ignore_index=True)
        selected = selected.dropna(subset=["edition_id"]).copy()
        selected[["user_id", "edition_id", "rank"]] = selected[["user_id", "edition_id", "rank"]].astype("int64")
        selected["final_score"] = pd.to_numeric(selected["final_score"], errors="coerce").fillna(0.0)
        return selected[["user_id", "edition_id", "rank", "final_score"]]


class MLRanker:
    """ML-based ranker that scores aggregated candidates and falls back safely."""

    def __init__(
        self,
        model_dir: str = "artifacts/models",
        source_weights: dict[str, float] | None = None,
        recent_days: int = 30,
    ) -> None:
        if xgb is None or CatBoostClassifier is None or CatBoostRanker is None:
            raise RuntimeError("xgboost/catboost are not available in the environment")

        self.model_dir = Path(model_dir)
        self.source_weights = {str(k): float(v) for k, v in (source_weights or {}).items()}
        self.recent_days = int(recent_days)

        with open(self.model_dir / "ensemble_weights.json", "r", encoding="utf-8") as f:
            self.weights = json.load(f)
        with open(self.model_dir / "feature_cols.pkl", "rb") as f:
            self.feature_cols = list(pickle.load(f))

        self.xgb_read = xgb.XGBClassifier()
        self.xgb_read.load_model(str(self.model_dir / "xgb_read.json"))
        self.xgb_any = xgb.XGBClassifier()
        self.xgb_any.load_model(str(self.model_dir / "xgb_any.json"))

        self.cb_read = CatBoostClassifier()
        self.cb_read.load_model(str(self.model_dir / "cb_read.cbm"))
        self.cb_any = CatBoostClassifier()
        self.cb_any.load_model(str(self.model_dir / "cb_any.cbm"))
        self.cb_ranker = CatBoostRanker()
        self.cb_ranker.load_model(str(self.model_dir / "cb_ranker.cbm"))

        self.user_factors: dict[int, Any] = {}
        self.item_factors: dict[int, Any] = {}
        user_factors_path = self.model_dir / "user_factors.pkl"
        item_factors_path = self.model_dir / "item_factors.pkl"
        if user_factors_path.exists() and item_factors_path.exists():
            with open(user_factors_path, "rb") as f:
                self.user_factors = pickle.load(f)
            with open(item_factors_path, "rb") as f:
                self.item_factors = pickle.load(f)

    def _load_or_build_long_features(self, dataset: Dataset) -> pd.DataFrame:
        features_path = Path("artifacts/features.parquet")
        if features_path.exists():
            try:
                return pd.read_parquet(features_path)
            except Exception:
                pass
        return build_features_frame(dataset, recent_days=self.recent_days)

    def _aggregate_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        scored = _source_score_features(candidates, self.source_weights)
        if scored.empty:
            return pd.DataFrame(columns=["user_id", "edition_id"])

        agg = (
            scored.groupby(["user_id", "edition_id"], as_index=False)
            .agg(
                gen_score_max=("score", "max"),
                gen_score_mean=("score", "mean"),
                gen_score_sum=("score", "sum"),
                rrf_sum=("rrf_score", "sum"),
                score_norm_sum=("weighted_score_norm", "sum"),
                source_count=("source", "nunique"),
                source_weight_sum=("source_weight", "sum"),
                best_source_rank=("source_rank", "min"),
            )
        )
        agg["support_density"] = agg["source_weight_sum"] / agg["source_count"].clip(lower=1.0)

        source_flags = pd.crosstab(
            index=[scored["user_id"], scored["edition_id"]],
            columns=scored["source"],
        )
        if not source_flags.empty:
            source_flags.columns = [f"src_{str(col)}" for col in source_flags.columns]
            source_flags = source_flags.reset_index()
            agg = agg.merge(source_flags, on=["user_id", "edition_id"], how="left")
        return agg.fillna(0.0)

    def _build_features(self, candidates: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
        base = self._aggregate_candidates(candidates)
        if base.empty:
            return base

        long_features = self._load_or_build_long_features(dataset)

        user_feature_types = [
            "user_n_interactions",
            "user_n_read",
            "user_n_wishlist",
            "user_read_share",
        ]
        edition_feature_types = [
            "edition_n_interactions",
            "edition_n_read",
            "edition_n_wishlist",
            "edition_read_rate",
            "edition_wishlist_rate",
            "edition_popularity_all",
            "edition_popularity_recent",
            "edition_popularity_last_year",
        ]

        user_stats = long_features[long_features["feature_type"].isin(user_feature_types)][["feature_type", "user_id", "value"]]
        if not user_stats.empty:
            user_stats = user_stats.pivot(index="user_id", columns="feature_type", values="value").reset_index()
            user_stats.columns.name = None
            base = base.merge(user_stats, on="user_id", how="left")

        edition_stats = long_features[long_features["feature_type"].isin(edition_feature_types)][["feature_type", "edition_id", "value"]]
        if not edition_stats.empty:
            edition_stats = edition_stats.pivot(index="edition_id", columns="feature_type", values="value").reset_index()
            edition_stats.columns.name = None
            base = base.merge(edition_stats, on="edition_id", how="left")

        catalog = dataset.catalog_df[
            [
                "edition_id",
                "book_id",
                "author_id",
                "publisher_id",
                "language_id",
                "publication_year",
                "age_restriction",
            ]
        ].drop_duplicates()
        base = base.merge(catalog, on="edition_id", how="left")

        main_genre = (
            dataset.book_genres_df.groupby("book_id")["genre_id"]
            .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else pd.NA)
            .reset_index()
            .rename(columns={"genre_id": "main_genre_id"})
        )
        base = base.merge(main_genre, on="book_id", how="left")

        def _top_pref(feature_type: str, entity_col: str, target_name: str) -> pd.DataFrame:
            pref = long_features[long_features["feature_type"] == feature_type][["user_id", entity_col, "value"]].copy()
            if pref.empty:
                return pd.DataFrame(columns=["user_id", target_name])
            pref = pref.sort_values(["user_id", "value", entity_col], ascending=[True, False, True])
            pref = pref.groupby("user_id", as_index=False).head(1)[["user_id", entity_col]]
            return pref.rename(columns={entity_col: target_name})

        base = base.merge(_top_pref("user_genre_profile", "genre_id", "preferred_genre_id"), on="user_id", how="left")
        base = base.merge(_top_pref("user_author_profile", "author_id", "preferred_author_id"), on="user_id", how="left")
        base = base.merge(_top_pref("user_publisher_profile", "publisher_id", "preferred_publisher_id"), on="user_id", how="left")
        base = base.merge(_top_pref("user_language_profile", "language_id", "preferred_language_id"), on="user_id", how="left")

        base["genre_match"] = (base["main_genre_id"] == base["preferred_genre_id"]).fillna(False).astype(int)
        base["author_match"] = (base["author_id"] == base["preferred_author_id"]).fillna(False).astype(int)
        base["publisher_match"] = (base["publisher_id"] == base["preferred_publisher_id"]).fillna(False).astype(int)
        base["language_match"] = (base["language_id"] == base["preferred_language_id"]).fillna(False).astype(int)

        any_interactions = dataset.interactions_df[["user_id", "edition_id"]].drop_duplicates().assign(has_interacted=1)
        base = base.merge(any_interactions, on=["user_id", "edition_id"], how="left")
        base["has_interacted"] = base["has_interacted"].fillna(0).astype(int)

        if self.user_factors and self.item_factors:
            def _mf_score(row: pd.Series) -> float:
                user_vec = self.user_factors.get(int(row["user_id"]))
                item_vec = self.item_factors.get(int(row["edition_id"]))
                if user_vec is None or item_vec is None:
                    return 0.0
                try:
                    return float(np.dot(np.asarray(user_vec), np.asarray(item_vec)))
                except Exception:
                    return 0.0

            base["mf_score"] = base.apply(_mf_score, axis=1)
        else:
            base["mf_score"] = 0.0

        for col in self.feature_cols:
            if col not in base.columns:
                base[col] = 0.0

        numeric_cols = [col for col in self.feature_cols if col not in {"user_id", "edition_id"}]
        for col in numeric_cols:
            base[col] = pd.to_numeric(base[col], errors="coerce").fillna(0.0)

        return base

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        candidates = _prepare_candidates(candidates)
        if candidates.empty:
            return self._fallback_only(dataset, k)

        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(seen.assign(_seen=1), on=["user_id", "edition_id"], how="left")
        filtered = filtered[filtered["_seen"].isna()].drop(columns=["_seen"])
        if filtered.empty:
            return self._fallback_only(dataset, k)

        df_features = self._build_features(filtered, dataset)
        if df_features.empty:
            return self._fallback_only(dataset, k)

        X_test = df_features[self.feature_cols].copy()
        for col in X_test.columns:
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce").fillna(0.0)

        p_read_xgb = self.xgb_read.predict_proba(X_test)[:, 1]
        p_any_xgb = self.xgb_any.predict_proba(X_test)[:, 1]
        score_xgb = self.weights["w1"] * p_read_xgb + self.weights["w2"] * p_any_xgb

        p_read_cb = self.cb_read.predict_proba(X_test)[:, 1]
        p_any_cb = self.cb_any.predict_proba(X_test)[:, 1]
        score_cb = self.weights["w1"] * p_read_cb + self.weights["w2"] * p_any_cb

        score_rank = self.cb_ranker.predict(X_test)

        base_ens = self.weights["alpha"] * score_xgb + (1.0 - self.weights["alpha"]) * score_cb
        final_pred = (1.0 - self.weights["beta"]) * base_ens + self.weights["beta"] * score_rank

        scored = df_features[["user_id", "edition_id"]].copy()
        scored["final_score"] = final_pred
        scored = scored.sort_values(["user_id", "final_score", "edition_id"], ascending=[True, False, True])
        selected = scored.groupby("user_id", group_keys=False).head(k).copy()
        selected["rank"] = selected.groupby("user_id").cumcount() + 1
        selected = selected[["user_id", "edition_id", "rank", "final_score"]]
        selected = self._apply_fallback(selected, dataset, k)
        return selected.sort_values(["user_id", "rank", "edition_id"]).reset_index(drop=True)

    def _fallback_only(self, dataset: Dataset, k: int) -> pd.DataFrame:
        return SimpleBlendRanker(self.source_weights)._fallback_only(dataset, k)

    def _apply_fallback(self, selected: pd.DataFrame, dataset: Dataset, k: int) -> pd.DataFrame:
        return SimpleBlendRanker(self.source_weights)._apply_fallback(selected, dataset, k)


def rank_predictions(
    dataset: Dataset,
    candidates: pd.DataFrame,
    source_weights: dict[str, float],
    k: int,
    ranker_type: str = "ml",
    model_dir: str = "artifacts/models",
    recent_days: int = 30,
) -> pd.DataFrame:
    """Rank candidate set using configured strategy and safe fallback."""
    use_ml_ranker = False
    if ranker_type == "ml" and xgb is not None and CatBoostClassifier is not None and CatBoostRanker is not None:
        model_path = Path(model_dir)
        required_files = [
            "xgb_read.json",
            "xgb_any.json",
            "cb_read.cbm",
            "cb_any.cbm",
            "cb_ranker.cbm",
            "ensemble_weights.json",
            "feature_cols.pkl",
        ]
        use_ml_ranker = all((model_path / file_name).exists() for file_name in required_files)

    if use_ml_ranker:
        ranker = MLRanker(model_dir=model_dir, source_weights=source_weights, recent_days=recent_days)
    else:
        ranker = SimpleBlendRanker(source_weights=source_weights)

    return ranker.rank(dataset=dataset, candidates=candidates, k=int(k))
