"""
Unit tests for the content-based recommender.

Run with: pytest tests/
"""

import sys
from pathlib import Path

import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

from data_loader import load_movies, load_tags, build_content_soup, get_user_ratings, sample_user_ids  # noqa: E402
from recommender import ContentBasedRecommender  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def movies():
    return load_movies(DATA_DIR / "movies.csv")


@pytest.fixture(scope="module")
def tags():
    return load_tags(DATA_DIR / "tags.csv")


@pytest.fixture(scope="module")
def movies_with_soup(movies, tags):
    return build_content_soup(movies, tags)


@pytest.fixture(scope="module")
def fitted_model(movies_with_soup):
    model = ContentBasedRecommender()
    model.fit(movies_with_soup)
    return model


def test_movies_load_with_expected_shape(movies):
    assert len(movies) > 80_000
    assert set(movies.columns) >= {"movieId", "title", "genres"}


def test_content_soup_is_nonempty_for_most_movies(movies_with_soup):
    empty_soup = (movies_with_soup["content_soup"].str.strip() == "").sum()
    assert empty_soup < len(movies_with_soup) * 0.1  # fewer than 10% totally empty


def test_model_fits_without_error(fitted_model):
    assert fitted_model.tfidf_matrix is not None
    assert fitted_model.tfidf_matrix.shape[0] == len(fitted_model.movies)


def test_similar_movies_returns_requested_count(fitted_model):
    sims = fitted_model.similar_movies("Toy Story", top_n=5)
    assert len(sims) == 5
    assert "similarity" in sims.columns


def test_similar_movies_excludes_query_itself(fitted_model):
    sims = fitted_model.similar_movies("Toy Story (1995)", top_n=10)
    assert not (sims["title"] == "Toy Story (1995)").any()


def test_similar_movies_finds_known_sequel(fitted_model):
    """Sanity check: Toy Story's most similar movie should be a Toy Story sequel."""
    sims = fitted_model.similar_movies("Toy Story (1995)", top_n=3)
    assert sims.iloc[0]["title"].startswith("Toy Story")


def test_similar_movies_unknown_title_raises(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.similar_movies("Definitely Not A Real Movie Title XYZ123", top_n=5)


def test_get_user_ratings_returns_only_that_user(tmp_path):
    """Streamed user-ratings lookup should only return rows for the requested user."""
    ratings_path = DATA_DIR / "ratings.csv"
    sample_ids = sample_user_ids(ratings_path, n_users=1)
    user_id = sample_ids[0]
    user_ratings = get_user_ratings(ratings_path, user_id)
    assert len(user_ratings) > 0
    assert (user_ratings["userId"] == user_id).all()


def test_recommend_for_unknown_user_raises(fitted_model):
    with pytest.raises(ValueError):
        fitted_model.recommend_for_user(
            user_id=-1, ratings_path=DATA_DIR / "ratings.csv", top_n=10
        )
