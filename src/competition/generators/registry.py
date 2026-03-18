
"""Registry for participant-configurable generator factories."""

from __future__ import annotations

from collections.abc import Callable

from src.competition.generators.global_popularity import GlobalPopularityGenerator
from src.competition.generators.recent_author import RecentAuthorGenerator
from src.competition.generators.recent_genre import RecentGenrePopularityGenerator
from src.competition.generators.user_author import UserAuthorGenerator
from src.competition.generators.user_genre import UserGenrePopularityGenerator
from src.competition.generators.user_language import UserLanguagePopularityGenerator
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


def _build_recent_genre(params: dict[str, float], tqdm_enabled: bool) -> object:
    return RecentGenrePopularityGenerator(
        recent_days=float(params.get("recent_days", 45.0)),
        genre_smoothing=float(params.get("genre_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_user_author(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserAuthorGenerator(
        author_smoothing=float(params.get("author_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_recent_author(params: dict[str, float], tqdm_enabled: bool) -> object:
    return RecentAuthorGenerator(
        recent_days=float(params.get("recent_days", 45.0)),
        author_smoothing=float(params.get("author_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_user_publisher(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserPublisherGenerator(
        publisher_smoothing=float(params.get("publisher_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


def _build_user_language(params: dict[str, float], tqdm_enabled: bool) -> object:
    return UserLanguagePopularityGenerator(
        language_smoothing=float(params.get("language_smoothing", 1.0)),
        show_progress=tqdm_enabled,
    )


GENERATOR_REGISTRY: dict[str, GeneratorFactory] = {
    "global_popularity": _build_global_popularity,
    "user_genre": _build_user_genre,
    "recent_genre": _build_recent_genre,
    "user_author": _build_user_author,
    "recent_author": _build_recent_author,
    "user_publisher": _build_user_publisher,
    "user_language": _build_user_language,
}


def build_generator(name: str, params: dict[str, float], tqdm_enabled: bool = False) -> object:
    try:
        factory = GENERATOR_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(GENERATOR_REGISTRY))
        raise ValueError(f"Unknown generator name: {name}. Available: {available}") from exc
    return factory(params, tqdm_enabled)
