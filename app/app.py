
# ---------------------------------------------------------
# ReelMind — Streamlit movie recommendation application
# ---------------------------------------------------------

import re
import requests
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import gdown
import zipfile

from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from sklearn.decomposition import TruncatedSVD


# ---------------------------------------------------------
# Configure the Streamlit page
# ---------------------------------------------------------

st.set_page_config(
    page_title="ReelMind",
    page_icon="🎬",
    layout="wide"
)


# ---------------------------------------------------------
# Project paths and model downloads
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "data" / "processed"
DATA_PATH.mkdir(parents=True, exist_ok=True)

MOVIES_PATH = DATA_PATH / "movies_content.csv"
RATINGS_PATH = DATA_PATH / "ratings_cf.csv"

RATINGS_FILE_ID = "1mRPWi3Nn0OAYeFJNgYO9DOsCf5enzOt6"

if not MOVIES_PATH.exists():

    gdown.download(
        id="1Vdiyx1p1blRDV5NWPM9RrLpws5uHDNIt",
        output=str(MOVIES_PATH),
        quiet=False
    )


MODELS_PATH = PROJECT_DIR / "models"

MODEL_FILE = MODELS_PATH / "tfidf_vectorizer.joblib"

if not MODEL_FILE.exists():

    MODELS_ARCHIVE = PROJECT_DIR / "models.zip"

    gdown.download(
        id="1veQWMmwXtkX8HSPDsK7dLap1TKQ72IvB",
        output=str(MODELS_ARCHIVE),
        quiet=False
    )

    with zipfile.ZipFile(MODELS_ARCHIVE, "r") as zip_ref:
        zip_ref.extractall(PROJECT_DIR)

    MODELS_ARCHIVE.unlink()


# ---------------------------------------------------------
# Load movie metadata
# ---------------------------------------------------------

@st.cache_data
def load_movies():

    data = pd.read_csv(MOVIES_PATH)

    data["movieId"] = data["movieId"].astype(int)

    return data


movies_content = load_movies()

MOVIE_ID_TO_ROW = {
    int(movie_id): row_index
    for row_index, movie_id in enumerate(
        movies_content["movieId"]
    )
}


# ---------------------------------------------------------
# Load content-based model
# ---------------------------------------------------------

@st.cache_resource
def load_content_model():

    vectorizer = joblib.load(
        MODELS_PATH / "tfidf_vectorizer.joblib"
    )

    matrix = load_npz(
        MODELS_PATH / "tfidf_matrix.npz"
    )

    return vectorizer, matrix


tfidf_vectorizer, tfidf_matrix = load_content_model()


if tfidf_matrix.shape[0] != len(movies_content):

    st.error(
        "The number of rows in tfidf_matrix.npz does not match "
        "movies_content.csv."
    )

    st.stop()


# ---------------------------------------------------------
# Load also-rated model
# ---------------------------------------------------------

@st.cache_resource
def load_also_rated_model():

    matrix = load_npz(
        MODELS_PATH / "movie_user_matrix.npz"
    )

    ids = np.load(
        MODELS_PATH / "movie_ids_aw.npy"
    )

    index = joblib.load(
        MODELS_PATH / "movie_to_index_aw.joblib"
    )

    counts = (
        pd.read_csv(
            MODELS_PATH / "movie_user_counts.csv",
            index_col=0
        )["user_count"]
        .reindex(ids)
        .to_numpy()
    )

    if len(counts) != len(ids) or np.isnan(counts).any():

        raise ValueError(
            "Movie user counts could not be aligned with movie_ids_aw."
        )

    return matrix, ids, index, counts


(
    movie_user_matrix_aw,
    movie_ids_aw,
    movie_to_index_aw,
    movie_user_counts_aw
) = load_also_rated_model()


# ---------------------------------------------------------
# Load collaborative model
# ---------------------------------------------------------

@st.cache_resource
def load_collaborative_model():

    svd = joblib.load(
        MODELS_PATH / "collaborative_svd.joblib"
    )

    user_index = joblib.load(
        MODELS_PATH / "user_to_index.joblib"
    )

    movie_index = joblib.load(
        MODELS_PATH / "movie_to_index.joblib"
    )

    users = np.load(
        MODELS_PATH / "user_ids.npy"
    )

    movies = np.load(
        MODELS_PATH / "movie_ids.npy"
    )

    factors = np.load(
        MODELS_PATH / "user_factors.npy"
    )

    return svd, user_index, movie_index, users, movies, factors


(
    collaborative_svd,
    user_to_index,
    movie_to_index,
    user_ids,
    movie_ids,
    user_factors
) = load_collaborative_model()


# ---------------------------------------------------------
# Content-based recommender
# ---------------------------------------------------------

def recommend_similar_movies(movie_id, n=10):

    movie_id = int(movie_id)

    if movie_id not in MOVIE_ID_TO_ROW:
        return pd.DataFrame()

    row_index = MOVIE_ID_TO_ROW[movie_id]

    movie_vector = tfidf_matrix[row_index]

    similarity_scores = (
        movie_vector @ tfidf_matrix.T
    ).toarray().ravel()

    similarity_scores[row_index] = -np.inf

    top_indices = np.argsort(
        similarity_scores
    )[::-1][:n]

    recommendations = movies_content.iloc[top_indices][
        ["movieId", "title", "genres_clean"]
    ].copy()

    recommendations["similarity"] = (
        similarity_scores[top_indices]
    )

    return recommendations


# ---------------------------------------------------------
# Also-rated recommender
# ---------------------------------------------------------

def recommend_also_rated(movie_id, n=3):

    movie_id = int(movie_id)

    if movie_id not in movie_to_index_aw:
        return pd.DataFrame()

    item_index = movie_to_index_aw[movie_id]

    user_indices = (
        movie_user_matrix_aw[item_index].indices
    )

    if len(user_indices) == 0:
        return pd.DataFrame()

    related_movies = (
        movie_user_matrix_aw[:, user_indices]
    )

    cooccurrence_counts = np.asarray(
        related_movies.sum(axis=1)
    ).ravel()

    denominator = np.sqrt(
        movie_user_counts_aw[item_index]
        * movie_user_counts_aw
    )

    similarity_scores = np.divide(
        cooccurrence_counts,
        denominator,
        out=np.zeros_like(
            cooccurrence_counts,
            dtype=float
        ),
        where=denominator > 0
    )

    similarity_scores[item_index] = 0

    valid_indices = np.flatnonzero(
        similarity_scores > 0
    )

    if len(valid_indices) == 0:
        return pd.DataFrame()

    top_indices = valid_indices[
        np.argsort(
            similarity_scores[valid_indices]
        )[::-1][:n]
    ]

    recommendations = pd.DataFrame({

        "movieId": movie_ids_aw[
            top_indices
        ].astype(int),

        "also_rated_score": similarity_scores[
            top_indices
        ]

    })

    recommendations = recommendations.merge(
        movies_content[
            ["movieId", "title", "genres_clean"]
        ],
        on="movieId",
        how="inner"
    )

    return recommendations[
        [
            "movieId",
            "title",
            "genres_clean",
            "also_rated_score"
        ]
    ]


# ---------------------------------------------------------
# Personalized collaborative recommender
# ---------------------------------------------------------

def recommend_for_user(user_id, n=3):

    user_id = int(user_id)

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[user_id]

    user_vector = user_factors[user_index]

    movie_scores = (
        user_vector @ collaborative_svd.components_
    )

    movie_scores = np.clip(
        movie_scores,
        0.5,
        5.0
    )

    ranked_indices = np.argsort(
        movie_scores
    )[::-1]

    top_indices = ranked_indices[:n]

    recommendations = pd.DataFrame({

        "movieId": movie_ids[
            top_indices
        ].astype(int),

        "recommendation_score": movie_scores[
            top_indices
        ]

    })

    recommendations = recommendations.merge(
        movies_content[
            ["movieId", "title", "genres_clean"]
        ],
        on="movieId",
        how="inner"
    )

    return recommendations[
        [
            "movieId",
            "title",
            "genres_clean",
            "recommendation_score"
        ]
    ]


# ---------------------------------------------------------
# Hybrid recommender
# ---------------------------------------------------------

HYBRID_WEIGHTS = {

    "content": 0.30,

    "collaborative": 0.50,

    "also_rated": 0.20

}


def normalize_recommendation_scores(
    recommendations,
    score_column,
    normalized_column
):

    if recommendations.empty:

        return pd.DataFrame(
            columns=["movieId", normalized_column]
        )

    result = recommendations[
        ["movieId", score_column]
    ].copy()

    result = result.dropna(
        subset=["movieId", score_column]
    ).drop_duplicates(
        subset=["movieId"]
    )

    result = result.sort_values(
        score_column,
        ascending=False
    ).reset_index(drop=True)

    if len(result) == 1:

        result[normalized_column] = 1.0

    else:

        result[normalized_column] = (
            1 - result.index / (len(result) - 1)
        )

    return result[
        ["movieId", normalized_column]
    ]


def recommend_hybrid(
    movie_id,
    user_id,
    n=3,
    candidate_limit=200
):

    content_recommendations = (
        recommend_similar_movies(
            movie_id,
            n=candidate_limit
        )
    )

    also_rated_recommendations = (
        recommend_also_rated(
            movie_id,
            n=candidate_limit
        )
    )

    collaborative_recommendations = (
        recommend_for_user(
            int(user_id),
            n=candidate_limit
        )
    )

    content_scores = normalize_recommendation_scores(
        content_recommendations,
        "similarity",
        "content_score"
    )

    collaborative_scores = normalize_recommendation_scores(
        collaborative_recommendations,
        "recommendation_score",
        "collaborative_score"
    )

    also_rated_scores = normalize_recommendation_scores(
        also_rated_recommendations,
        "also_rated_score",
        "also_rated_score_normalized"
    )

    hybrid_scores = content_scores.merge(
        collaborative_scores,
        on="movieId",
        how="outer"
    )

    hybrid_scores = hybrid_scores.merge(
        also_rated_scores,
        on="movieId",
        how="outer"
    )

    if hybrid_scores.empty:
        return pd.DataFrame()

    score_columns = [
        "content_score",
        "collaborative_score",
        "also_rated_score_normalized"
    ]

    hybrid_scores[score_columns] = (
        hybrid_scores[score_columns].fillna(0)
    )

    hybrid_scores["hybrid_score"] = (

        HYBRID_WEIGHTS["content"]
        * hybrid_scores["content_score"]

        + HYBRID_WEIGHTS["collaborative"]
        * hybrid_scores["collaborative_score"]

        + HYBRID_WEIGHTS["also_rated"]
        * hybrid_scores["also_rated_score_normalized"]

    )

    hybrid_scores = hybrid_scores[
        hybrid_scores["movieId"] != int(movie_id)
    ]

    hybrid_scores = hybrid_scores.sort_values(
        "hybrid_score",
        ascending=False
    )

    hybrid_recommendations = hybrid_scores.merge(
        movies_content[
            ["movieId", "title", "genres_clean"]
        ],
        on="movieId",
        how="inner"
    ).head(n).reset_index(drop=True)

    return hybrid_recommendations[
        [
            "movieId",
            "title",
            "genres_clean",
            "content_score",
            "collaborative_score",
            "also_rated_score_normalized",
            "hybrid_score"
        ]
    ]


# ---------------------------------------------------------
# Load ratings from Google Drive for evaluation
# ---------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_ratings_for_evaluation():

    if not RATINGS_PATH.exists():

        downloaded_file = gdown.download(
            id=RATINGS_FILE_ID,
            output=str(RATINGS_PATH),
            quiet=False
        )

        if downloaded_file is None or not RATINGS_PATH.exists():

            raise RuntimeError(
                "Could not download ratings_cf.csv from Google Drive. "
                "Check the file ID and sharing permissions."
            )

    ratings = pd.read_csv(
        RATINGS_PATH,
        usecols=[
            "userId",
            "movieId",
            "rating",
            "timestamp"
        ],
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "timestamp": "int64"
        }
    )

    return ratings


# ---------------------------------------------------------
# Evaluation settings
# ---------------------------------------------------------

EVALUATION_USER_SAMPLE = 1000

EVALUATION_K = 10

EVALUATION_CANDIDATE_LIMIT = 200

EVALUATION_SVD_COMPONENTS = 50


# ---------------------------------------------------------
# Evaluation helper functions
# ---------------------------------------------------------

def get_top_movie_ids(
    scores,
    candidate_movie_ids,
    seen_movie_ids,
    n
):

    scores = np.asarray(
        scores,
        dtype=float
    ).copy()

    candidate_movie_ids = np.asarray(
        candidate_movie_ids,
        dtype=int
    )

    seen_indices = [
        index
        for index, movie_id in enumerate(candidate_movie_ids)
        if int(movie_id) in seen_movie_ids
    ]

    if seen_indices:
        scores[seen_indices] = -np.inf

    valid_indices = np.flatnonzero(
        np.isfinite(scores)
    )

    if len(valid_indices) == 0:
        return []

    top_indices = valid_indices[
        np.argsort(
            scores[valid_indices]
        )[::-1][:n]
    ]

    return candidate_movie_ids[
        top_indices
    ].astype(int).tolist()


def rank_normalized_scores(movie_ids_list):

    if not movie_ids_list:
        return {}

    if len(movie_ids_list) == 1:
        return {
            int(movie_ids_list[0]): 1.0
        }

    denominator = len(movie_ids_list) - 1

    return {
        int(movie_id): 1 - rank / denominator
        for rank, movie_id in enumerate(movie_ids_list)
    }


def calculate_ranking_metrics(
    recommended_ids,
    relevant_movie_id,
    k=10
):

    top_k = recommended_ids[:k]

    if relevant_movie_id in top_k:

        rank = top_k.index(relevant_movie_id)

        precision = 1.0 / k

        recall = 1.0

        f1 = (
            2 * precision * recall
            / (precision + recall)
        )

        ndcg = 1.0 / np.log2(rank + 2)

    else:

        precision = 0.0
        recall = 0.0
        f1 = 0.0
        ndcg = 0.0

    return {

        "Precision@10": precision,

        "Recall@10": recall,

        "F1@10": f1,

        "NDCG@10": ndcg

    }


# ---------------------------------------------------------
# Run model evaluation
# ---------------------------------------------------------

def run_model_evaluation(ratings):

    required_columns = {
        "userId",
        "movieId",
        "rating",
        "timestamp"
    }

    if not required_columns.issubset(ratings.columns):

        raise ValueError(
            "ratings_cf.csv must contain userId, movieId, "
            "rating and timestamp."
        )

    if ratings.empty:
        raise ValueError("ratings_cf.csv contains no records.")

    ratings = ratings.copy()

    ratings["userId"] = ratings["userId"].astype(int)

    ratings["movieId"] = ratings["movieId"].astype(int)

    # Temporal leave-one-out split:
    # the latest rating of every user is reserved for testing.

    ordered = ratings.sort_values(
        ["userId", "timestamp"],
        kind="mergesort"
    )

    test = ordered.groupby(
        "userId",
        sort=False
    ).tail(1)

    train = ordered.drop(
        index=test.index
    )

    # Relevant interactions are ratings >= 4.0.

    positive_test = test[
        test["rating"] >= 4.0
    ].copy()

    if positive_test.empty:

        raise ValueError(
            "No positive test ratings (rating >= 4.0) were found."
        )

    # Use a deterministic sample to keep the Streamlit evaluation practical.

    if len(positive_test) > EVALUATION_USER_SAMPLE:

        positive_test = positive_test.sample(
            n=EVALUATION_USER_SAMPLE,
            random_state=42
        )

    evaluation_user_ids = set(
        positive_test["userId"].astype(int)
    )

    train = train[
        train["userId"].isin(evaluation_user_ids)
    ].copy()

    # Keep only movies represented in the content metadata.

    train = train[
        train["movieId"].isin(MOVIE_ID_TO_ROW)
    ].copy()

    users_with_train = set(
        train["userId"].unique()
    )

    positive_test = positive_test[
        positive_test["userId"].isin(users_with_train)
    ]

    evaluation_user_ids = sorted(
        positive_test["userId"].astype(int).unique()
    )

    if len(evaluation_user_ids) < 2:

        raise ValueError(
            "Not enough users have training interactions and "
            "a positive held-out rating."
        )

    train = train[
        train["userId"].isin(evaluation_user_ids)
    ].copy()

    # Build a consistent user-item matrix using movie metadata order.

    evaluation_movie_ids = (
        movies_content["movieId"].astype(int).to_numpy()
    )

    movie_to_col = {
        int(movie_id): index
        for index, movie_id in enumerate(evaluation_movie_ids)
    }

    user_to_row_eval = {
        int(user_id): index
        for index, user_id in enumerate(evaluation_user_ids)
    }

    train = train[
        train["movieId"].isin(movie_to_col)
    ].copy()

    row_indices = train["userId"].map(
        user_to_row_eval
    ).to_numpy()

    col_indices = train["movieId"].map(
        movie_to_col
    ).to_numpy()

    rating_values = train["rating"].astype(
        float
    ).to_numpy()

    user_item_train = csr_matrix(
        (
            rating_values,
            (row_indices, col_indices)
        ),
        shape=(
            len(evaluation_user_ids),
            len(evaluation_movie_ids)
        ),
        dtype=np.float32
    )

    user_item_train.sum_duplicates()

    # Train a fresh SVD model using training data only.

    n_components = min(
        EVALUATION_SVD_COMPONENTS,
        min(user_item_train.shape) - 1
    )

    if n_components < 2:

        raise ValueError(
            "The evaluation sample is too small to train SVD."
        )

    evaluation_svd = TruncatedSVD(
        n_components=n_components,
        n_iter=5,
        random_state=42
    )

    evaluation_user_factors = (
        evaluation_svd.fit_transform(
            user_item_train
        )
    )

    # Build binary item-user interactions using training data only.

    binary_train = user_item_train.copy()

    binary_train.data[:] = 1.0

    item_user_train = binary_train.T.tocsr()

    item_user_counts = np.asarray(
        item_user_train.sum(axis=1)
    ).ravel()

    # User histories and held-out items.

    train_by_user = {
        int(user_id): group.sort_values(
            ["rating", "timestamp"],
            ascending=[False, False]
        )
        for user_id, group in train.groupby("userId")
    }

    test_movie_by_user = {
        int(row.userId): int(row.movieId)
        for row in positive_test.itertuples()
    }

    model_metric_rows = {

        "Content-Based": [],

        "Collaborative Filtering": [],

        "Also Rated": [],

        "Hybrid": []

    }

    evaluated_users = 0

    for user_id in evaluation_user_ids:

        user_train = train_by_user.get(user_id)

        if user_train is None or user_train.empty:
            continue

        relevant_movie_id = test_movie_by_user.get(user_id)

        if relevant_movie_id not in movie_to_col:
            continue

        # The most highly rated training movie is used as the
        # seed for Content-Based and Also Rated methods.

        seed_movie_id = int(
            user_train.iloc[0]["movieId"]
        )

        if seed_movie_id not in movie_to_col:
            continue

        seen_movie_ids = set(
            user_train["movieId"].astype(int).tolist()
        )

        seed_col = movie_to_col[seed_movie_id]

        seed_content_row = MOVIE_ID_TO_ROW[
            seed_movie_id
        ]

        # Content-Based recommendations.

        content_vector = tfidf_matrix[
            seed_content_row
        ]

        content_similarities = (
            content_vector @ tfidf_matrix.T
        ).toarray().ravel()

        content_recommendations = get_top_movie_ids(
            content_similarities,
            evaluation_movie_ids,
            seen_movie_ids,
            EVALUATION_CANDIDATE_LIMIT
        )

        # Collaborative Filtering recommendations.

        user_row = user_to_row_eval[user_id]

        user_vector = evaluation_user_factors[
            user_row
        ]

        cf_scores = (
            user_vector @ evaluation_svd.components_
        )

        collaborative_recommendations = get_top_movie_ids(
            cf_scores,
            evaluation_movie_ids,
            seen_movie_ids,
            EVALUATION_CANDIDATE_LIMIT
        )

        # Also Rated recommendations.

        seed_users = item_user_train[
            seed_col
        ].indices

        if len(seed_users) > 0:

            related_items = item_user_train[
                :,
                seed_users
            ]

            cooccurrence = np.asarray(
                related_items.sum(axis=1)
            ).ravel()

        else:

            cooccurrence = np.zeros(
                len(evaluation_movie_ids),
                dtype=float
            )

        denominator = np.sqrt(
            item_user_counts[seed_col]
            * item_user_counts
        )

        also_scores = np.divide(
            cooccurrence,
            denominator,
            out=np.zeros_like(
                cooccurrence,
                dtype=float
            ),
            where=denominator > 0
        )

        also_scores[also_scores <= 0] = -np.inf

        also_rated_recommendations = get_top_movie_ids(
            also_scores,
            evaluation_movie_ids,
            seen_movie_ids,
            EVALUATION_CANDIDATE_LIMIT
        )

        # Hybrid weighted rank-based fusion.

        content_rank_scores = rank_normalized_scores(
            content_recommendations
        )

        collaborative_rank_scores = rank_normalized_scores(
            collaborative_recommendations
        )

        also_rank_scores = rank_normalized_scores(
            also_rated_recommendations
        )

        candidate_ids = (
            set(content_rank_scores)
            | set(collaborative_rank_scores)
            | set(also_rank_scores)
        )

        hybrid_rank_scores = {}

        for candidate_id in candidate_ids:

            hybrid_rank_scores[candidate_id] = (

                HYBRID_WEIGHTS["content"]
                * content_rank_scores.get(candidate_id, 0.0)

                + HYBRID_WEIGHTS["collaborative"]
                * collaborative_rank_scores.get(candidate_id, 0.0)

                + HYBRID_WEIGHTS["also_rated"]
                * also_rank_scores.get(candidate_id, 0.0)

            )

        hybrid_recommendations = sorted(
            hybrid_rank_scores,
            key=lambda movie_id: hybrid_rank_scores[movie_id],
            reverse=True
        )[:EVALUATION_K]

        model_recommendations = {

            "Content-Based": content_recommendations,

            "Collaborative Filtering": collaborative_recommendations,

            "Also Rated": also_rated_recommendations,

            "Hybrid": hybrid_recommendations

        }

        for model_name, recommended_ids in model_recommendations.items():

            model_metric_rows[model_name].append(
                calculate_ranking_metrics(
                    recommended_ids,
                    relevant_movie_id,
                    k=EVALUATION_K
                )
            )

        evaluated_users += 1

    if evaluated_users == 0:

        raise ValueError(
            "No users could be evaluated. Check the movie IDs "
            "and the input data."
        )

    # Average metrics across evaluated users.

    results = []

    for model_name, metric_rows in model_metric_rows.items():

        if not metric_rows:
            continue

        metric_frame = pd.DataFrame(
            metric_rows
        )

        results.append({

            "Model": model_name,

            "Precision@10": metric_frame[
                "Precision@10"
            ].mean(),

            "Recall@10": metric_frame[
                "Recall@10"
            ].mean(),

            "F1@10": metric_frame[
                "F1@10"
            ].mean(),

            "NDCG@10": metric_frame[
                "NDCG@10"
            ].mean()

        })

    results_frame = pd.DataFrame(results)

    return results_frame, evaluated_users


# ---------------------------------------------------------
# Poster loader (OMDb)
# ---------------------------------------------------------

OMDB_API_KEY = "5f8668f1"


@st.cache_data(
    show_spinner=False,
    ttl=60 * 60 * 24 * 7
)
def get_poster_url(title):

    year_match = re.search(
        r"\((\d{4})\)\s*$",
        title
    )

    year = (
        year_match.group(1)
        if year_match
        else None
    )

    clean_title = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        title
    )

    clean_title = re.sub(
        r"\s*\(.*?\)",
        "",
        clean_title
    )

    article_match = re.match(
        r"^(.*), (The|A|An)$",
        clean_title
    )

    if article_match:

        clean_title = (
            f"{article_match.group(2)} "
            f"{article_match.group(1)}"
        )

    params = {
        "apikey": OMDB_API_KEY,
        "t": clean_title
    }

    if year:
        params["y"] = year

    try:

        response = requests.get(
            "https://www.omdbapi.com/",
            params=params,
            timeout=5
        )

        response.raise_for_status()

        data = response.json()

        poster = data.get("Poster")

        if poster and poster != "N/A":
            return poster

    except Exception:
        pass

    return None


def show_poster(title):

    poster_url = get_poster_url(title)

    if poster_url:

        st.image(
            poster_url,
            use_container_width=True
        )

    else:

        st.markdown(
            """
            <div class="poster-placeholder">
                🎬<br>Poster unavailable
            </div>
            """,
            unsafe_allow_html=True
        )


# ---------------------------------------------------------
# Display recommendation cards
# ---------------------------------------------------------

def display_movie_cards(
    recommendations,
    score_column,
    score_label
):

    if recommendations.empty:

        st.info(
            "No recommendations available."
        )

        return

    recommendations = recommendations.head(3)

    columns = st.columns(
        3,
        gap="medium"
    )

    for index, (_, row) in enumerate(
        recommendations.iterrows()
    ):

        with columns[index]:

            with st.container(border=True):

                title = str(row["title"])

                show_poster(title)

                st.markdown(
                    f'<div class="movie-title">{title}</div>',
                    unsafe_allow_html=True
                )

                genres = row["genres_clean"]

                if pd.isna(genres) or not genres:
                    genres = "Genre unavailable"

                st.caption(
                    str(genres).replace("|", " · ")
                )

                score = row[score_column]

                st.metric(
                    score_label,
                    f"{score:.3f}"
                )


# ---------------------------------------------------------
# Frontend styling
# ---------------------------------------------------------

st.markdown(
    """
    <style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --bg: #F2EAE1;
    --surface: #DEEAFF;
    --card: #D5E8F3;
    --card-hover: #C5DFEF;
    --chocolate: #594033;
    --chocolate-accent: #765441;
    --blue: #A8CDE3;
    --blue-dark: #79AFCF;
    --text: #493B34;
    --muted: #88786F;
    --border: #335082;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {
    background: var(--bg) !important;
    color: var(--text) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

h1, h2, h3, h4,
.hero-title,
.movie-title {
    font-family: 'Playfair Display', serif !important;
    color: var(--chocolate) !important;
}

p, label,
[data-testid="stMarkdownContainer"] {
    color: var(--text);
    font-family: 'DM Sans', sans-serif;
}

.hero-title {
    color: var(--chocolate) !important;
    font-size: 3.2rem;
    font-weight: 800;
    letter-spacing: -0.04em;
    line-height: 1.1;
    margin-bottom: .4rem;
}

.hero-subtitle {
    color: var(--chocolate-accent);
    font-size: 1.05rem;
    margin-bottom: 1.5rem;
    font-family: 'DM Sans', sans-serif;
}

.welcome-text {
    color: var(--muted);
    font-size: 1.05rem;
    line-height: 1.7;
}

.section-kicker {
    color: var(--chocolate-accent);
    font-size: .72rem;
    font-weight: 700;
    letter-spacing: .13em;
    text-transform: uppercase;
    margin-bottom: .2rem;
}

.accent-line {
    height: 3px;
    width: 64px;
    border-radius: 999px;
    background: var(--blue-dark);
    margin: .5rem 0 1.6rem 0;
}

.film-strip {
    width: 100%;
    overflow: hidden;
    position: relative;
    margin: 1.5rem 0 2rem 0;
    padding: 12px 0;
    background: #594033;
    border-radius: 10px;
    border-top: 5px solid #765441;
    border-bottom: 5px solid #765441;
}

.film-strip-track {
    display: flex;
    width: max-content;
    animation: film-scroll 45s linear infinite;
}

.film-strip-track img {
    width: 115px;
    height: 155px;
    object-fit: cover;
    border-radius: 5px;
    margin: 0 7px;
    flex-shrink: 0;
}

@keyframes film-scroll {
    from { transform: translateX(0); }
    to { transform: translateX(-50%); }
}

.movie-title {
    color: var(--chocolate-accent) !important;
    font-size: 1.15rem;
    font-weight: 700;
    line-height: 1.4;
    min-height: 2.75rem;
    margin: .15rem 0 .55rem 0;
}

[data-testid="stCaptionContainer"] {
    color: var(--muted) !important;
    font-family: 'DM Sans', sans-serif;
}

div[data-baseweb="select"] > div {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif;
}

div[data-baseweb="select"] > div:hover {
    border-color: var(--blue-dark) !important;
}

div[data-baseweb="popover"],
ul[data-baseweb="menu"] {
    background: var(--surface) !important;
}

li[role="option"] {
    background: var(--surface) !important;
    color: var(--text) !important;
}

li[role="option"]:hover {
    background: var(--card) !important;
}

[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
    background: var(--surface) !important;
    color: var(--text) !important;
    border: 1px solid var(--border) !important;
    border-radius: 9px !important;
    font-family: 'DM Sans', sans-serif !important;
}

[data-testid="stNumberInput"] input:focus,
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
    border-color: var(--blue-dark) !important;
    box-shadow: 0 0 0 1px var(--blue-dark) !important;
}

.stButton button {
    border-radius: 9px !important;
    border: 2px solid var(--blue-dark) !important;
    color: var(--chocolate) !important;
    background: var(--blue) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    transition: all .2s ease;
}

.stButton button:hover {
    border-color: var(--chocolate-accent) !important;
    color: #FFFFFF !important;
    background: var(--chocolate-accent) !important;
}

[data-testid="stMetric"] {
    background: var(--surface) !important;
    border: 2px solid var(--border) !important;
    border-radius: 12px !important;
    padding: .85rem !important;
}

[data-testid="stMetricLabel"] {
    color: var(--muted) !important;
}

[data-testid="stMetricValue"] {
    color: var(--chocolate-accent) !important;
    font-family: 'Playfair Display', serif !important;
    font-size: 1.3rem;
}

[data-testid="stImage"] img {
    border-radius: 10px;
    box-shadow: 0 4px 14px rgba(89, 64, 51, 0.25);
    margin-bottom: .6rem;
}

.poster-placeholder {
    background: var(--card);
    border: 2px dashed var(--blue-dark);
    border-radius: 10px;
    color: var(--muted);
    text-align: center;
    padding: 4rem 1rem;
    margin-bottom: .6rem;
    font-size: 1rem;
}

hr {
    border: 0 !important;
    border-top: 1px solid var(--border) !important;
    opacity: 1;
}

button, input, textarea,
[data-baseweb="select"] {
    font-family: 'DM Sans', sans-serif !important;
}

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# Application header
# ---------------------------------------------------------

st.markdown(
    '<div class="hero-title">🎬 ReelMind</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="hero-subtitle">'
    'Discover movies through content similarity, community behavior, '
    'and personalized recommendations.'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="accent-line"></div>',
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# Decorative movie poster strip
# ---------------------------------------------------------

movie_posters = [

    "https://image.tmdb.org/t/p/w500/6FfCtAuVAW8XJjZ7eWeLibRLWTw.jpg",

    "https://schicksalgemeinschaft.files.wordpress.com/2021/09/dune-part-one-poster.jpg",

    "https://cdn.mos.cms.futurecdn.net/xFQ8L37EP3ARaoFg8cQYCD.jpg",

    "https://images.squarespace-cdn.com/content/v1/571e7cc14c2f859b347c0167/1692714090768-2F0DBCXVMMJNODY75I07/GG.jpeg?format=1000w",

    "https://resizing.flixster.com/HUwAlW1QAya1vlIePUDv3kdzhIE%3D/ems.cHJkLWVtcy1hc3NldHMvbW92aWVzLzc1OGFlMDI0LTE1ZTEtNDE4ZS04Y2RmLWNjYzcyOWQyZmMyNi5qcGc%3D",

    "https://assets.st-note.com/img/1651745682102-Z98CwJlmQn.jpg?fit=bounds&height=2000&quality=85&width=2000",

    "https://velociraptor256.wordpress.com/wp-content/uploads/2015/10/martian-poster.jpg",

    "https://image.tmdb.org/t/p/w500/x2FJsf1ElAgr63Y3PNPtJrcmpoe.jpg",

    "https://filmartgallery.com/cdn/shop/products/The-Grand-Budapest-Hotel-Vintage-Movie-Poster-Original_1024x1024.jpg?v=1771943018",

    "https://www.tbsnews.net/sites/default/files/styles/infograph/public/images/2022/07/23/oppenheimer.jpg"

]

posters_html = "".join(
    f'<img src="{poster}" alt="Movie poster">'
    for poster in movie_posters * 2
)

st.markdown(
    f"""
    <div class="film-strip">
        <div class="film-strip-track">
            {posters_html}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ---------------------------------------------------------
# Movie selection
# ---------------------------------------------------------

st.markdown(
    '<div class="section-kicker">Movie discovery</div>',
    unsafe_allow_html=True
)

st.subheader("Choose a movie")

selected_movie = st.selectbox(
    "Start typing a movie title to search",
    movies_content["title"].sort_values().tolist(),
    index=None,
    placeholder="Search or select a movie...",
    label_visibility="collapsed"
)


# ---------------------------------------------------------
# Recommendation interface
# ---------------------------------------------------------

if selected_movie:

    selected_movie_id = int(
        movies_content.loc[
            movies_content["title"] == selected_movie,
            "movieId"
        ].iloc[0]
    )

    selected_movie_info = movies_content[
        movies_content["movieId"] == selected_movie_id
    ].iloc[0]

    # Selected movie

    st.divider()

    with st.container(border=True):

        poster_col, info_col = st.columns(
            [1, 3],
            gap="large"
        )

        with poster_col:

            show_poster(
                selected_movie_info["title"]
            )

        with info_col:

            st.markdown(
                '<div class="section-kicker">Selected movie</div>',
                unsafe_allow_html=True
            )

            st.header(
                selected_movie_info["title"]
            )

            genres = selected_movie_info["genres_clean"]

            if pd.isna(genres) or not genres:
                genres = "Genre unavailable"

            st.caption(
                str(genres).replace("|", " · ")
            )

            st.write(
                "Explore movies with similar content, movies rated "
                "by similar users, and personalized recommendations."
            )

    # Content-based recommendations

    st.divider()

    st.markdown(
        '<div class="section-kicker">'
        'Content-based recommendations'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("🍿 Movies You May Like")

    st.caption(
        "Based on movie genres and user-generated tags."
    )

    similar_movies = recommend_similar_movies(
        selected_movie_id,
        n=3
    )

    display_movie_cards(
        similar_movies,
        "similarity",
        "Similarity"
    )

    # Also-rated recommendations

    st.divider()

    st.markdown(
        '<div class="section-kicker">Community behavior</div>',
        unsafe_allow_html=True
    )

    st.header("👥 People Also Rated")

    st.caption(
        "Movies frequently rated by users who also rated this movie."
    )

    also_rated = recommend_also_rated(
        selected_movie_id,
        n=3
    )

    display_movie_cards(
        also_rated,
        "also_rated_score",
        "Affinity"
    )

    # Personalized recommendations

    st.divider()

    st.markdown(
        '<div class="section-kicker">Personalization</div>',
        unsafe_allow_html=True
    )

    st.header("🧠 Recommended For You")

    st.caption(
        "Personalized recommendations based on learned user preferences."
    )

    selected_user_id = st.number_input(
        "MovieLens User ID",
        min_value=int(user_ids.min()),
        max_value=int(user_ids.max()),
        value=100,
        step=1
    )

    personalized = recommend_for_user(
        int(selected_user_id),
        n=3
    )

    display_movie_cards(
        personalized,
        "recommendation_score",
        "Recommendation score"
    )

    # Hybrid recommendations

    st.divider()

    st.markdown(
        '<div class="section-kicker">'
        'Hybrid recommendation model'
        '</div>',
        unsafe_allow_html=True
    )

    st.header("✨ Hybrid Recommendations")

    st.caption(
        "Combines content similarity, collaborative filtering, "
        "and community rating patterns into one recommendation list."
    )

    hybrid_recommendations = recommend_hybrid(
        movie_id=selected_movie_id,
        user_id=int(selected_user_id),
        n=3
    )

    display_movie_cards(
        hybrid_recommendations,
        "hybrid_score",
        "Hybrid score"
    )

else:

    # Welcome section

    st.divider()

    with st.container(border=True):

        st.markdown(
            '<div class="section-kicker">Welcome</div>',
            unsafe_allow_html=True
        )

        st.header("Welcome to ReelMind 👋")

        st.markdown(
            '<div class="welcome-text">'
            'Choose a movie above to discover recommendations '
            'from four recommendation engines.'
            '</div>',
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown(
        '<div class="section-kicker">Recommendation engines</div>',
        unsafe_allow_html=True
    )

    st.header("How ReelMind works")

    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium"
    )

    with col1:

        with st.container(border=True):

            st.subheader("🎯 Similar Movies")

            st.write(
                "Find movies with similar genres and tags "
                "using TF-IDF and cosine similarity."
            )

    with col2:

        with st.container(border=True):

            st.subheader("👥 People Also Rated")

            st.write(
                "Discover movies that are commonly rated "
                "by the same users."
            )

    with col3:

        with st.container(border=True):

            st.subheader("🧠 Personalized")

            st.write(
                "Generate recommendations for a specific "
                "MovieLens user using collaborative filtering."
            )

    with col4:

        with st.container(border=True):

            st.subheader("✨ Hybrid")

            st.write(
                "Combine content-based, collaborative, and "
                "community-based recommendations using "
                "a weighted scoring approach."
            )


# ---------------------------------------------------------
# Model Evaluation
# ---------------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-kicker">Performance analysis</div>',
    unsafe_allow_html=True
)

st.header("📊 Model Evaluation")

st.caption(
    "Compare Content-Based, Collaborative Filtering, Also Rated, "
    "and Hybrid recommendation models using ranking metrics."
)

st.write(
    "The evaluation uses a temporal holdout: the latest rating "
    "of each user is reserved for testing. Ratings of 4.0 or higher "
    "are treated as relevant. A separate SVD model is trained "
    "using training interactions only."
)

if st.button(
    "▶ Run Evaluation",
    key="run_model_evaluation"
):

    try:

        with st.spinner(
            "Loading ratings and evaluating recommendation models. "
            "This may take several minutes..."
        ):

            evaluation_ratings = (
                load_ratings_for_evaluation()
            )

            evaluation_results, evaluated_user_count = (
                run_model_evaluation(
                    evaluation_ratings
                )
            )

            st.session_state[
                "reelmind_evaluation_results"
            ] = evaluation_results

            st.session_state[
                "reelmind_evaluated_user_count"
            ] = evaluated_user_count

    except Exception as error:

        st.error(
            f"Evaluation could not be completed: {error}"
        )


if "reelmind_evaluation_results" in st.session_state:

    evaluation_results = st.session_state[
        "reelmind_evaluation_results"
    ]

    evaluated_user_count = st.session_state[
        "reelmind_evaluated_user_count"
    ]

    st.success(
        f"Evaluation completed for {evaluated_user_count:,} users."
    )

    st.subheader("Evaluation results")

    st.dataframe(
        evaluation_results.style.format({

            "Precision@10": "{:.4f}",

            "Recall@10": "{:.4f}",

            "F1@10": "{:.4f}",

            "NDCG@10": "{:.4f}"

        }),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Metric comparison")

    chart_data = evaluation_results.set_index(
        "Model"
    )[
        [
            "Precision@10",
            "Recall@10",
            "F1@10",
            "NDCG@10"
        ]
    ]

    st.bar_chart(chart_data)

    st.caption(
        "All metrics are averaged over evaluated users and displayed "
        "as decimal values in the interval [0, 1]."
    )


# ---------------------------------------------------------
# Footer
# ---------------------------------------------------------

st.divider()

st.caption(
    """
    <div style="text-align: center; color: #88786F;">
        ReelMind was made with ♥️ by Kulinich Anastasiia © 2026
    </div>
    """,
    unsafe_allow_html=True
)
