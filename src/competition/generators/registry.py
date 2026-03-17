"""Registry for participant-configurable generator factories."""

from __future__ import annotations

from collections.abc import Callable

from src.competition.generators.global_popularity import GlobalPopularityGenerator
from src.competition.generators.user_author import UserAuthorGenerator
from src.competition.generators.user_genre import UserGenrePopularityGenerator
from src.competition.generators.user_recent_genre import UserRecentGenreGenerator
from src.competition.generators.user_post_incident import UserPostIncidentGenerator
from src.competition.generators.hybrid_profile import HybridProfileGenerator
from src.competition.generators.user_publisher import UserPublisherGenerator

GeneratorFactory = Callable[[dict[str, float], bool], object]


def _build_global_popularity(params: dict[str, float], tqdm_enabled: bool) -> object:
    del params
    return GlobalPopularityGenerator(show_progress=tqdm_enabled)


def _build_user_genre(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserGenrePopularityGenerator(
        genre_smoothing=float(params.get("genre_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_user_author(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserAuthorGenerator(
        author_smoothing=float(params.get("author_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


GENERATOR_REGISTRY: dict[str, GeneratorFactory] = {
    "global_popularity": _build_global_popularity,
    "user_genre": _build_user_genre,
    "user_author": _build_user_author,
}

def build_generator(name: str, params: dict[str, float], tqdm_enabled: bool = False) -> object:
    """Instantiate a configured generator factory by name.

    Args:
        name: Generator identifier from YAML config.
        params: Generator parameter mapping from YAML config.
        tqdm_enabled: Whether generator may display progress bars.

    Returns:
        Concrete generator instance implementing `.generate(...)`.

    Raises:
        ValueError: If no registered generator matches `name`.
    """
    try:
        factory = GENERATOR_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(GENERATOR_REGISTRY))
        raise ValueError(f"Unknown generator name: {name}. Available: {available}") from exc
    return factory(params, tqdm_enabled)

def _build_user_recent_genre(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserRecentGenreGenerator(
        genre_smoothing=float(params.get("genre_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_user_post_incident(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserPostIncidentGenerator(
        genre_smoothing=float(params.get("genre_smoothing", 1.0)),
        author_smoothing=float(params.get("author_smoothing", 1.0)),
        post_weight=float(params.get("post_weight", 0.7)),
        show_progress=tqdm_enabled,
    )


def _build_hybrid_profile(params: dict[str, float], tqdm_enabled: bool) -> object:
    weights = params.get("weights", {})
    if isinstance(weights, dict):
        weights = {
            "genre_before": float(weights.get("genre_before", 0.3)),
            "author_before": float(weights.get("author_before", 0.3)),
            "genre_post": float(weights.get("genre_post", 0.2)),
            "author_post": float(weights.get("author_post", 0.2)),
        }
    return HybridProfileGenerator(
        weights=weights,
        smoothing=float(params.get("smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


GENERATOR_REGISTRY: dict[str, GeneratorFactory] = {
    "global_popularity": _build_global_popularity,
    "user_genre": _build_user_genre,
    "user_author": _build_user_author,
    "user_recent_genre": _build_user_recent_genre,
    "user_post_incident": _build_user_post_incident,
    "hybrid_profile": _build_hybrid_profile,
}

def _build_user_publisher(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserPublisherGenerator(
        publisher_smoothing=float(params.get("publisher_smoothing", 1.0)),  # ← ПРАВИЛЬНО
        show_progress=tqdm_enabled,
    )

GENERATOR_REGISTRY["user_publisher"] = _build_user_publisher