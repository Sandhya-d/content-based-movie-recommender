# Content-Based Movie Recommendation Engine

A simple content-based recommendation system built using the MovieLens dataset. The system recommends movies based on genres and user tags using TF-IDF and cosine similarity.

## Project Overview

This project recommends:

- Movies similar to a given movie
- Personalized movie recommendations for a user based on previously liked movies

The recommendation model is built using movie content rather than user similarity.

## Project Structure

```text
content-based-recommender/
├── data/
│   ├── movies.csv
│   ├── tags.csv
│   └── ratings.csv
├── src/
│   ├── data_loader.py
│   ├── recommender.py
│   ├── evaluate.py
│   └── main.py
├── tests/
├── notebooks/
├── outputs/
├── docs/
│   └── design.md
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run the recommendation system:

```bash
python src/main.py
```

Run the tests:

```bash
pytest tests/ -v
```

## Recommendation Approach

The model combines movie genres and tags into a single text feature. TF-IDF is used to convert the text into vectors, and Nearest Neighbors with cosine similarity is used to find similar movies.

## Evaluation

The recommendation quality is evaluated using Precision@10 and Recall@10.

| Metric | Value |
|--------|-------|
| Precision@10 | 0.075 |
| Recall@10 | 0.075 |

## Example

**Input**

```
Movie: The Matrix
```

**Output**

- Matrix Reloaded
- Matrix Revolutions
- Tron
- Avalon
- The Thirteenth Floor

## Technologies Used

- Python 3.11+
- pandas
- numpy
- scikit-learn
- matplotlib
- pytest

## Future Improvements

- Hybrid recommendation system
- Additional movie features
- Better ranking methods
