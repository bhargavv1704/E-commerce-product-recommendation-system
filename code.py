"""E‑Commerce Product Recommendation System
================================================
A single, self‑contained module that implements three lightweight recommenders:

1. *PopularityRecommender* – Returns the top‑N most‑purchased items.
2. *CollaborativeFilteringRecommender* – Item‑to‑item model using Truncated SVD on an implicit
   user–item matrix, followed by a Pearson‑correlation similarity lookup.
3. *ContentBasedRecommender* – Keyword / search‑query matcher that clusters product descriptions
   with TF‑IDF + K‑Means and surfaces items drawn from the closest cluster.

The classes share a minimal scikit‑learn‑style API: fit() followed by recommend().

Usage example (also reproduced in the README):
python
from pathlib import Path
import pandas as pd
from recommendation_system import (
    PopularityRecommender,
    CollaborativeFilteringRecommender,
    ContentBasedRecommender,
)

# ----------------------------------------------------------------------------
# 1. Popularity‑based (cold‑start)   -----------------------------------------
# ----------------------------------------------------------------------------
ratings = pd.read_csv("data/raw/ratings_Beauty.csv").dropna()
pop_rec = PopularityRecommender()
pop_rec.fit(ratings)
print(pop_rec.recommend(top_n=10))

# ----------------------------------------------------------------------------
# 2. Collaborative filtering (after at least one purchase)  ------------------
# ----------------------------------------------------------------------------
collab_rec = CollaborativeFilteringRecommender(n_components=10)
collab_rec.fit(ratings.head(10_000))  # small subset for demo
print(collab_rec.recommend(product_id="6117036094", threshold=0.90, top_n=10))

# ----------------------------------------------------------------------------
# 3. Content‑based (no ratings at all)   -------------------------------------
# ----------------------------------------------------------------------------
products = pd.read_csv(
    "data/raw/product_descriptions.csv", usecols=["product_uid", "product_description"]
).dropna()
content_rec = ContentBasedRecommender(n_clusters=10)
content_rec.fit(products)
print(content_rec.recommend(query="cutting tool", top_terms=True))

"""
from _future_ import annotations

from typing import List

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _validate_dataframe(df: pd.DataFrame, expected_cols: List[str]) -> None:
    """Ensure df contains expected_cols; raise ValueError otherwise."""
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame is missing columns: {missing}")


# ---------------------------------------------------------------------------
# Popularity‑based recommender
# ---------------------------------------------------------------------------

class PopularityRecommender:
    """Recommends the globally most‑popular products.

    Parameters
    ----------
    min_interactions : int, default=0
        Ignore items that have been purchased fewer than min_interactions times.
    """

    def _init_(self, min_interactions: int = 0):
        self.min_interactions = min_interactions
        self._popular: pd.Index | None = None

    # ---------------------------------------------------------------------
    def fit(self, ratings: pd.DataFrame) -> "PopularityRecommender":
        _validate_dataframe(ratings, ["ProductId"])
        counts = ratings.groupby("ProductId").size()
        if self.min_interactions:
            counts = counts[counts >= self.min_interactions]
        self._popular = counts.sort_values(ascending=False).index
        return self

    # ---------------------------------------------------------------------
    def recommend(self, top_n: int = 10) -> List[str]:
        if self._popular is None:
            raise RuntimeError("You must call fit before recommend.")
        return list(self._popular[:top_n])


# ---------------------------------------------------------------------------
# Model‑based collaborative filtering recommender
# ---------------------------------------------------------------------------

class CollaborativeFilteringRecommender:
    """Item‑item collaborative filtering using Truncated SVD & Pearson similarity.

    Parameters
    ----------
    n_components : int, default=20
        Dimensionality of the latent space.
    min_ratings_per_item : int, default=1
        Ignore items with fewer interactions before training (helps stability).
    """

    def _init_(self, n_components: int = 20, min_ratings_per_item: int = 1):
        self.n_components = n_components
        self.min_ratings_per_item = min_ratings_per_item
        self._item_index: List[str] | None = None
        self._correlation: NDArray[np.floating] | None = None

    # ---------------------------------------------------------------------
    def fit(self, ratings: pd.DataFrame) -> "CollaborativeFilteringRecommender":
        _validate_dataframe(ratings, ["UserId", "ProductId", "Rating"])

        # Filter infrequent items (optional)
        item_counts = ratings.groupby("ProductId").size()
        frequent_items = item_counts[item_counts >= self.min_ratings_per_item].index
        ratings = ratings[ratings["ProductId"].isin(frequent_items)]

        # Build user‑item interaction matrix (implicit‑style counts)
        util = ratings.pivot_table(
            values="Rating", index="UserId", columns="ProductId", fill_value=0
        )
        if util.empty:
            raise ValueError("Utility matrix is empty after filtering – nothing to train on.")

        # Dimensionality reduction – Truncated SVD (works on sparse as well)
        svd = TruncatedSVD(n_components=self.n_components, random_state=42)
        latent = svd.fit_transform(util.T)  # shape: (n_items, n_components)

        # Pearson correlation between items in latent space
        corr = np.corrcoef(latent)

        self._item_index = list(util.columns)
        self._correlation = corr
        return self

    # ---------------------------------------------------------------------
    def recommend(
        self,
        product_id: str,
        threshold: float = 0.90,
        top_n: int = 10,
        exclude_self: bool = True,
    ) -> List[str]:
        if self._correlation is None or self._item_index is None:
            raise RuntimeError("You must call fit before recommend.")
        try:
            idx = self._item_index.index(product_id)
        except ValueError as exc:
            raise ValueError(f"Product {product_id!r} was not present during training.") from exc

        sims = self._correlation[idx]
        candidates = [pid for pid, sim in zip(self._item_index, sims) if sim >= threshold]
        if exclude_self and product_id in candidates:
            candidates.remove(product_id)
        return candidates[:top_n]


# ---------------------------------------------------------------------------
# Content‑based recommender (TF‑IDF + K‑Means)
# ---------------------------------------------------------------------------

class ContentBasedRecommender:
    """Clusters product descriptions and surfaces cluster‑level recommendations.

    Designed for the zero‑ratings cold‑start scenario.

    Parameters
    ----------
    n_clusters : int
        Number of K‑Means clusters.
    max_features : int, default=20_000
        Vocabulary size cap for the TF‑IDF vectoriser.
    """

    def _init_(self, n_clusters: int = 10, max_features: int = 20_000):
        self.n_clusters = n_clusters
        self.max_features = max_features
        self._vectoriser: TfidfVectorizer | None = None
        self._kmeans: KMeans | None = None
        self._product_ids: NDArray[np.int64] | None = None
        self._X: NDArray[np.floating] | None = None

    # ---------------------------------------------------------------------
    def fit(self, products: pd.DataFrame) -> "ContentBasedRecommender":
        _validate_dataframe(products, ["product_uid", "product_description"])
        self._vectoriser = TfidfVectorizer(stop_words="english", max_features=self.max_features)
        X = self._vectoriser.fit_transform(products["product_description"])
        self._kmeans = KMeans(n_clusters=self.n_clusters, init="k-means++", n_init=10, random_state=42)
        self._kmeans.fit(X)

        self._product_ids = products["product_uid"].values
        self._X = X
        return self

    # ---------------------------------------------------------------------
    def recommend(
        self, query: str, top_n: int = 10, top_terms: bool = False
    ) -> List[str]:
        """Return product IDs (or cluster keywords) for a free‑text query.

        If top_terms is True we instead return the top TF‑IDF terms in the
        predicted cluster – handy for debugging and demo purposes.
        """
        if self._vectoriser is None or self._kmeans is None:
            raise RuntimeError("You must call fit before recommend.")

        q_vec = self._vectoriser.transform([query])
        cluster_id = int(self._kmeans.predict(q_vec)[0])

        if top_terms:
            # Show the most important words in the cluster
            terms = np.array(self._vectoriser.get_feature_names_out())
            order_centroids = self.kmeans.cluster_centers.argsort(axis=1)[:, ::-1]
            return terms[order_centroids[cluster_id, :10]].tolist()

        # Otherwise, return IDs of products inside the cluster (simple heuristic)
        member_mask = self.kmeans.labels == cluster_id
        member_ids = self._product_ids[member_mask]
        return member_ids[:top_n].tolist()


# ---------------------------------------------------------------------------
# Entry‑point CLI helper (optional)
# ---------------------------------------------------------------------------
if _name_ == "_main_":  # pragma: no cover
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Demo runner for the recommendation system module.")
    parser.add_argument("ratings_csv", type=str, help="Path to ratings CSV (Amazon format)")
    parser.add_argument(
        "products_csv", type=str, help="Path to product descriptions CSV (Home‑Depot format)"
    )
    args = parser.parse_args()

    ratings_path = Path(args.ratings_csv)
    products_path = Path(args.products_csv)

    if not ratings_path.exists() or not products_path.exists():
        raise SystemExit("Provided CSV paths are invalid – aborting.")

    # Popularity
    ratings_df = pd.read_csv(ratings_path).dropna()
    pop_rec = PopularityRecommender().fit(ratings_df)
    print("\nTop‑10 popular items:")
    print(pop_rec.recommend())

    # Collab filtering (small subset for speed)
    collab_rec = CollaborativeFilteringRecommender(n_components=10).fit(ratings_df.head(10_000))
    seed_pid = ratings_df["ProductId"].iloc[0]
    print(f"\nItems similar to '{seed_pid}':")
    print(collab_rec.recommend(seed_pid))

    # Content‑based
    prod_df = pd.read_csv(products_path, usecols=["product_uid", "product_description"]).dropna()
    content_rec = ContentBasedRecommender(n_clusters=10).fit(prod_df)
    print("\nCluster keywords for query 'cutting tool':")
    print(content_rec.recommend("cutting tool", top_terms=True))