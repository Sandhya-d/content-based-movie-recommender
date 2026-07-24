"""
Main entry point: load data, fit the content-based recommender,
evaluate it, and generate example outputs.

Usage
-----
    python src/main.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))

from data_loader import (  # noqa: E402
    load_movies, load_tags, build_content_soup,
    sample_user_ids, get_ratings_for_users, get_user_ratings,
)
from recommender import ContentBasedRecommender  # noqa: E402
from evaluate import evaluate_content_based  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

EXAMPLE_MOVIE_TITLES = ["Matrix, The", "Toy Story", "Dark Knight"]
N_EVAL_USERS = 300


def main() -> None:
    OUTPUTS_DIR.mkdir(exist_ok=True)

    print("=== Loading data ===")
    t0 = time.time()
    movies = load_movies(DATA_DIR / "movies.csv")
    tags = load_tags(DATA_DIR / "tags.csv")
    movies_soup = build_content_soup(movies, tags)
    print(f"Movies: {len(movies):,}  |  Tags: {len(tags):,}  |  loaded in {time.time()-t0:.1f}s")

    data_quality = {
        "n_movies": len(movies),
        "n_tags": len(tags),
        "movies_missing_genres": int((movies["genres"] == "(no genres listed)").sum()),
        "movies_with_no_tags": int((movies_soup["tags_text"] == "").sum()),
    }
    with open(OUTPUTS_DIR / "data_quality_report.json", "w") as f:
        json.dump(data_quality, f, indent=2)
    print(json.dumps(data_quality, indent=2))

    print("\n=== Fitting content-based model (TF-IDF + Nearest Neighbors) ===")
    t0 = time.time()
    model = ContentBasedRecommender()
    model.fit(movies_soup)
    print(f"Fit in {time.time()-t0:.1f}s  |  TF-IDF matrix shape: {model.tfidf_matrix.shape}")

    print(f"\n=== Evaluating (leave-some-out, {N_EVAL_USERS} sampled users) ===")
    t0 = time.time()
    user_ids = sample_user_ids(DATA_DIR / "ratings.csv", n_users=N_EVAL_USERS)
    eval_ratings = get_ratings_for_users(DATA_DIR / "ratings.csv", set(user_ids))
    print(f"Collected ratings for {len(user_ids)} sampled users in {time.time()-t0:.1f}s "
          f"({len(eval_ratings):,} ratings total)")

    metrics = evaluate_content_based(model, eval_ratings, k=10, min_rating=4.0, holdout_frac=0.3)
    print("Evaluation metrics:", json.dumps(metrics, indent=2))
    with open(OUTPUTS_DIR / "evaluation_report.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("\n=== Example: similar_movies ===")
    all_similar = []
    for title in EXAMPLE_MOVIE_TITLES:
        sims = model.similar_movies(title, top_n=10)
        sims.insert(0, "query_title", title)
        all_similar.append(sims)
        print(f"\nMovies similar to '{title}':")
        print(sims[["title", "similarity"]].to_string(index=False))

    import pandas as pd
    pd.concat(all_similar, ignore_index=True).to_csv(OUTPUTS_DIR / "example_similar_movies.csv", index=False)

    print("\n=== Example: recommend_for_user ===")
    example_user = user_ids[0]
    try:
        recs = model.recommend_for_user(example_user, DATA_DIR / "ratings.csv", top_n=10)
        recs.insert(0, "user_id", example_user)
        recs.to_csv(OUTPUTS_DIR / "example_user_recommendations.csv", index=False)
        print(f"\nTop 10 recommendations for user {example_user}:")
        print(recs[["title", "profile_similarity"]].to_string(index=False))
    except ValueError as exc:
        print(f"Skipping user {example_user}: {exc}")

    print(f"\nAll outputs saved to: {OUTPUTS_DIR}")


if __name__ == "__main__":
    main()
