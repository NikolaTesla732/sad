"""Ranking logic for participant solution outputs."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRanker

from src.platform.core.dataset import Dataset


class SimpleBlendRanker:
    """Blend sources with weighted scores and enforce top-k per user."""

    def __init__(self, source_weights: dict[str, float] | None = None) -> None:
        self.source_weights = source_weights or {}

    def _apply_weights(self, candidates: pd.DataFrame) -> pd.DataFrame:
        weighted = candidates.copy()
        weighted["weight"] = weighted["source"].map(self.source_weights).fillna(1.0)
        weighted["final_score"] = weighted["score"] * weighted["weight"]
        return weighted

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        print(f"\n[SimpleBlendRanker] Starting ranking for {len(dataset.targets_df)} target users...")
        print(f"[SimpleBlendRanker] Input candidates: {len(candidates)} rows")

        if candidates.empty:
            print("[SimpleBlendRanker] ⚠️  WARNING: No candidates provided! Using fallback only.")
            return self._fallback_only(dataset, k)

        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(
            seen.assign(_seen=1),
            on=["user_id", "edition_id"],
            how="left",
        )
        filtered = filtered[filtered["_seen"].isna()].drop(columns=["_seen"])

        n_filtered = len(candidates) - len(filtered)
        print(f"[SimpleBlendRanker] Filtered out {n_filtered} seen-positive interactions")
        print(f"[SimpleBlendRanker] Candidates after filtering: {len(filtered)} rows")

        if filtered.empty:
            print("[SimpleBlendRanker] ⚠️  WARNING: All candidates were seen positives! Using fallback only.")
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

        users_with_full_k = (selected.groupby("user_id").size() >= k).sum()
        users_needing_fallback = len(dataset.targets_df) - users_with_full_k

        if users_needing_fallback > 0:
            print(f"[SimpleBlendRanker] ⚠️  {users_needing_fallback} users have < {k} candidates, applying fallback...")

        completed = self._apply_fallback(selected, dataset, k)

        print(f"[SimpleBlendRanker] ✓ Final output: {len(completed)} rows for {completed['user_id'].nunique()} users")
        return completed.sort_values(["user_id", "rank"]).reset_index(drop=True)

    def _fallback_only(self, dataset: Dataset, k: int) -> pd.DataFrame:
        print(f"[SimpleBlendRanker._fallback_only] Generating fallback for {len(dataset.targets_df)} users...")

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

        print(f"[SimpleBlendRanker._fallback_only] ✓ Generated {len(rows)} fallback rows")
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
            print(f"[SimpleBlendRanker._apply_fallback] Added {len(missing_rows)} fallback rows")
            selected = pd.concat([selected, pd.DataFrame(missing_rows)], ignore_index=True)
        else:
            print("[SimpleBlendRanker._apply_fallback] No fallback needed (all users have k candidates)")

        return selected


class MLRanker:
    """ML-based ranker using trained XGBoost + CatBoost ensemble."""

    def __init__(
        self,
        model_dir: str = "artifacts/models",
        source_weights: dict[str, float] | None = None,
    ) -> None:
        print(f"\n{'=' * 60}")
        print(f"[MLRanker] INITIALIZING ML RANKER")
        print(f"{'=' * 60}")
        print(f"[MLRanker] Model directory: {model_dir}")

        self.model_dir = Path(model_dir)
        self.source_weights = source_weights or {}

        print(f"[MLRanker] Loading ensemble weights...")
        with open(self.model_dir / "ensemble_weights.json", "r") as f:
            self.weights = json.load(f)
        print(f"[MLRanker] ✓ Weights: w1={self.weights['w1']}, w2={self.weights['w2']}, alpha={self.weights['alpha']}, beta={self.weights['beta']}")

        print(f"[MLRanker] Loading feature columns...")
        with open(self.model_dir / "feature_cols.pkl", "rb") as f:
            self.feature_cols = pickle.load(f)
        print(f"[MLRanker] ✓ {len(self.feature_cols)} features loaded")

        print(f"[MLRanker] Loading XGBoost models...")
        self.xgb_read = xgb.XGBClassifier()
        self.xgb_read.load_model(str(self.model_dir / "xgb_read.json"))
        print(f"[MLRanker] ✓ xgb_read.json loaded")

        self.xgb_any = xgb.XGBClassifier()
        self.xgb_any.load_model(str(self.model_dir / "xgb_any.json"))
        print(f"[MLRanker] ✓ xgb_any.json loaded")

        print(f"[MLRanker] Loading CatBoost models...")
        self.cb_read = CatBoostClassifier()
        self.cb_read.load_model(str(self.model_dir / "cb_read.cbm"))
        print(f"[MLRanker] ✓ cb_read.cbm loaded")

        self.cb_any = CatBoostClassifier()
        self.cb_any.load_model(str(self.model_dir / "cb_any.cbm"))
        print(f"[MLRanker] ✓ cb_any.cbm loaded")

        print(f"[MLRanker] Loading CatBoostRanker...")
        self.cb_ranker = CatBoostRanker()
        self.cb_ranker.load_model(str(self.model_dir / "cb_ranker.cbm"))
        print(f"[MLRanker] ✓ cb_ranker.cbm loaded")

        try:
            print(f"[MLRanker] Loading collaborative factors...")
            with open(self.model_dir / "user_factors.pkl", "rb") as f:
                self.user_factors = pickle.load(f)
            with open(self.model_dir / "item_factors.pkl", "rb") as f:
                self.item_factors = pickle.load(f)
            print(f"[MLRanker] ✓ SVD factors loaded ({len(self.user_factors)} users, {len(self.item_factors)} items)")
        except FileNotFoundError:
            self.user_factors = {}
            self.item_factors = {}
            print(f"[MLRanker] ⚠️  SVD factors not found, skipping collaborative features")

        print(f"{'=' * 60}")
        print(f"[MLRanker] ✓ ML RANKER READY")
        print(f"{'=' * 60}\n")

    def _build_features(self, candidates: pd.DataFrame, dataset: Dataset) -> pd.DataFrame:
        print(f"[MLRanker._build_features] Building features for {len(candidates)} candidates...")

        df = candidates.copy()

        # === 1. Basic aggregates ===
        try:
            features_df = pd.read_parquet("artifacts/features.parquet")

            user_stats = features_df[
                features_df["feature_type"].isin([
                    "user_n_interactions", "user_n_read", "user_n_wishlist", "user_read_share"
                ])
            ].pivot(index="user_id", columns="feature_type", values="value").reset_index()
            user_stats.columns.name = None

            edition_stats = features_df[
                features_df["feature_type"].isin([
                    "edition_n_interactions", "edition_n_read", "edition_n_wishlist",
                    "edition_read_rate", "edition_wishlist_rate"
                ])
            ].pivot(index="edition_id", columns="feature_type", values="value").reset_index()
            edition_stats.columns.name = None

            df = df.merge(user_stats, on="user_id", how="left")
            df = df.merge(edition_stats, on="edition_id", how="left")
            print(f"[MLRanker._build_features] ✓ Loaded aggregates from features.parquet")
        except Exception as e:
            print(f"[MLRanker._build_features] ⚠️  Could not load features.parquet ({e}), computing on the fly...")
            positives = dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])]

            user_stats = positives.groupby("user_id").agg(
                user_n_interactions=("edition_id", "nunique"),
                user_n_read=("event_type", lambda x: (x == 2).sum()),
                user_n_wishlist=("event_type", lambda x: (x == 1).sum()),
            ).reset_index()
            user_stats["user_read_share"] = user_stats["user_n_read"] / (user_stats["user_n_interactions"] + 1e-6)

            edition_stats = positives.groupby("edition_id").agg(
                edition_n_interactions=("user_id", "nunique"),
                edition_n_read=("event_type", lambda x: (x == 2).sum()),
                edition_n_wishlist=("event_type", lambda x: (x == 1).sum()),
            ).reset_index()
            edition_stats["edition_read_rate"] = edition_stats["edition_n_read"] / (edition_stats["edition_n_interactions"] + 1e-6)
            edition_stats["edition_wishlist_rate"] = edition_stats["edition_n_wishlist"] / (edition_stats["edition_n_interactions"] + 1e-6)

            df = df.merge(user_stats, on="user_id", how="left")
            df = df.merge(edition_stats, on="edition_id", how="left")

        # === 2. Interaction features ===
        train_set = set(
            dataset.interactions_df[["user_id", "edition_id"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        df["has_interacted"] = df.apply(
            lambda r: int((r["user_id"], r["edition_id"]) in train_set), axis=1
        )

        # === 3. Genre features ===
        edition_to_book = dataset.catalog_df[["edition_id", "book_id"]].drop_duplicates()
        df = df.merge(edition_to_book, on="edition_id", how="left")

        book_main_genre = (
            dataset.book_genres_df.groupby("book_id")["genre_id"]
            .agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else -1)
            .reset_index()
            .rename(columns={"genre_id": "genre"})
        )
        df = df.merge(book_main_genre, on="book_id", how="left")

        # === ИСПРАВЛЕНО: preferred_genre ===
        user_genre_counts = (
            dataset.interactions_df[dataset.interactions_df["event_type"].isin([1, 2])]
            .merge(edition_to_book, on="edition_id")
            .merge(book_main_genre, on="book_id")
            .groupby(["user_id", "genre"])["edition_id"]
            .count()
            .reset_index(name="count")
        )

        if not user_genre_counts.empty:
            user_genre_pref = user_genre_counts.loc[
                user_genre_counts.groupby("user_id")["count"].idxmax()
            ][["user_id", "genre"]].rename(columns={"genre": "preferred_genre"})
        else:
            user_genre_pref = pd.DataFrame(columns=["user_id", "preferred_genre"])

        df = df.merge(user_genre_pref, on="user_id", how="left")
        df["genre_match"] = (df["genre"] == df["preferred_genre"]).fillna(0).astype(int)
        print(f"[MLRanker._build_features] ✓ Added genre features")

        # === 4. Source features ===
        if "source" in df.columns:
            source_dummies = pd.get_dummies(df["source"], prefix="src")
            df = pd.concat([df, source_dummies], axis=1)
            print(f"[MLRanker._build_features] ✓ Added {len(source_dummies.columns)} source one-hot features")

        # === 5. Generator score ===
        if "score" in df.columns:
            df["gen_score"] = df["score"]

        # === 6. Fill missing ===
        df = df.fillna(0)

        # === 7. Ensure all feature columns exist ===
        for col in self.feature_cols:
            if col not in df.columns:
                df[col] = 0

        print(f"[MLRanker._build_features] ✓ Built {len(self.feature_cols)} features")
        return df

    def rank(self, dataset: Dataset, candidates: pd.DataFrame, k: int) -> pd.DataFrame:
        print(f"\n{'=' * 60}")
        print(f"[MLRanker] STARTING ML RANKING")
        print(f"{'=' * 60}")
        print(f"[MLRanker] Target users: {len(dataset.targets_df)}")
        print(f"[MLRanker] Input candidates: {len(candidates)} rows")

        if candidates.empty:
            print("[MLRanker] ⚠️  WARNING: No candidates provided! Using fallback only.")
            return self._fallback_only(dataset, k)

        seen = dataset.seen_positive_df[["user_id", "edition_id"]].drop_duplicates()
        filtered = candidates.merge(
            seen.assign(_seen=1),
            on=["user_id", "edition_id"],
            how="left",
        )
        filtered = filtered[filtered["_seen"].isna()].drop(columns=["_seen"])

        n_filtered = len(candidates) - len(filtered)
        print(f"[MLRanker] Filtered out {n_filtered} seen-positive interactions")
        print(f"[MLRanker] Candidates after filtering: {len(filtered)} rows")

        if filtered.empty:
            print("[MLRanker] ⚠️  WARNING: All candidates were seen positives! Using fallback only.")
            return self._fallback_only(dataset, k)

        df_features = self._build_features(filtered, dataset)

        X_test = df_features[self.feature_cols]
        print(f"[MLRanker] Feature matrix shape: {X_test.shape}")

        print(f"[MLRanker] Making predictions with XGBoost...")
        p_read_xgb = self.xgb_read.predict_proba(X_test)[:, 1]
        p_any_xgb = self.xgb_any.predict_proba(X_test)[:, 1]
        score_xgb = self.weights["w1"] * p_read_xgb + self.weights["w2"] * p_any_xgb

        print(f"[MLRanker] Making predictions with CatBoost...")
        p_read_cb = self.cb_read.predict_proba(X_test)[:, 1]
        p_any_cb = self.cb_any.predict_proba(X_test)[:, 1]
        score_cb = self.weights["w1"] * p_read_cb + self.weights["w2"] * p_any_cb

        print(f"[MLRanker] Making predictions with CatBoostRanker...")
        score_rank = self.cb_ranker.predict(X_test)

        print(f"[MLRanker] Combining predictions (ensemble)...")
        base_ens = self.weights["alpha"] * score_xgb + (1 - self.weights["alpha"]) * score_cb
        final_pred = (1 - self.weights["beta"]) * base_ens + self.weights["beta"] * score_rank

        df_features["final_score"] = final_pred

        blended = (
            df_features.groupby(["user_id", "edition_id"], as_index=False)["final_score"]
            .max()
            .sort_values(["user_id", "final_score", "edition_id"], ascending=[True, False, True])
        )

        selected = blended.groupby("user_id", group_keys=False).head(k).copy()
        selected["rank"] = selected.groupby("user_id").cumcount() + 1
        selected = selected[["user_id", "edition_id", "rank", "final_score"]]

        users_with_full_k = (selected.groupby("user_id").size() >= k).sum()
        users_needing_fallback = len(dataset.targets_df) - users_with_full_k

        if users_needing_fallback > 0:
            print(f"[MLRanker] ⚠️  {users_needing_fallback} users have < {k} candidates, applying fallback...")

        completed = self._apply_fallback(selected, dataset, k)

        print(f"[MLRanker] ✓ Final output: {len(completed)} rows for {completed['user_id'].nunique()} users")
        print(f"{'=' * 60}")
        print(f"[MLRanker] ✓ ML RANKING COMPLETE")
        print(f"{'=' * 60}\n")

        return completed.sort_values(["user_id", "rank"]).reset_index(drop=True)

    def _fallback_only(self, dataset: Dataset, k: int) -> pd.DataFrame:
        print(f"[MLRanker._fallback_only] Generating fallback for {len(dataset.targets_df)} users...")
        return SimpleBlendRanker(self.source_weights)._fallback_only(dataset, k)

    def _apply_fallback(
        self,
        selected: pd.DataFrame,
        dataset: Dataset,
        k: int,
    ) -> pd.DataFrame:
        return SimpleBlendRanker(self.source_weights)._apply_fallback(selected, dataset, k)


def rank_predictions(
    dataset: Dataset,
    candidates: pd.DataFrame,
    source_weights: dict[str, float],
    k: int,
    ranker_type: str = "ml",
    model_dir: str = "artifacts/models",
) -> pd.DataFrame:
    """Rank candidate set using configured blend strategy."""
    print(f"\n{'=' * 60}")
    print(f"[rank_predictions] RANKING STAGE STARTED")
    print(f"{'=' * 60}")
    print(f"[rank_predictions] Requested ranker type: {ranker_type.upper()}")
    print(f"[rank_predictions] Target users: {len(dataset.targets_df)}")
    print(f"[rank_predictions] Input candidates: {len(candidates)} rows")
    print(f"{'=' * 60}\n")

    use_ml_ranker = False

    if ranker_type == "ml":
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

        missing_files = []
        for file in required_files:
            if not (model_path / file).exists():
                missing_files.append(file)

        if missing_files:
            print(f"[rank_predictions] ⚠️  ML RANKER NOT AVAILABLE")
            print(f"[rank_predictions] Reason: Missing model files:")
            for file in missing_files:
                print(f"[rank_predictions]   - {model_path / file}")
            print(f"[rank_predictions] Falling back to SimpleBlendRanker")
            print(f"[rank_predictions] To use ML ranker, run training notebook first:")
            print(f"[rank_predictions]   uv run jupyter notebooks/train_ranker.ipynb")
            use_ml_ranker = False
        else:
            print(f"[rank_predictions] ✓ All model files found")
            use_ml_ranker = True
    else:
        print(f"[rank_predictions] SimpleBlendRanker requested in config")
        use_ml_ranker = False

    if use_ml_ranker:
        print(f"[rank_predictions] ✓ Using ML RANKER (XGBoost + CatBoost ensemble)")
        ranker = MLRanker(model_dir=model_dir, source_weights=source_weights)
    else:
        print(f"[rank_predictions] ✓ Using SimpleBlendRanker (heuristic baseline)")
        ranker = SimpleBlendRanker(
            source_weights={key: float(value) for key, value in source_weights.items()}
        )

    print(f"\n[rank_predictions] Calling ranker.rank()...\n")
    result = ranker.rank(dataset=dataset, candidates=candidates, k=int(k))

    print(f"\n{'=' * 60}")
    print(f"[rank_predictions] ✓ RANKING STAGE COMPLETE")
    print(f"{'=' * 60}\n")

    return result