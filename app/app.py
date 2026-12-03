
# Build a clean Streamlit movie recommendation application

# ---------------------------------------------------------
# Import libraries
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
from scipy.sparse import load_npz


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

MOVIES_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "movies_content.csv"
)

if not MOVIES_PATH.exists():

    MOVIES_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    gdown.download(
        id="1Vdiyx1p1blRDV5NWPM9RrLpws5uHDNIt",
        output=str(MOVIES_PATH),
        quiet=False
    )


MODELS_PATH = PROJECT_DIR / "models"

MODEL_FILE = (
    MODELS_PATH
    / "tfidf_vectorizer.joblib"
)

if not MODEL_FILE.exists():

    MODELS_ARCHIVE = (
        PROJECT_DIR
        / "models.zip"
    )

    gdown.download(
        id="1veQWMmwXtkX8HSPDsK7dLap1TKQ72IvB",
        output=str(MODELS_ARCHIVE),
        quiet=False
    )

    with zipfile.ZipFile(
        MODELS_ARCHIVE,
        "r"
    ) as zip_ref:

        zip_ref.extractall(PROJECT_DIR)

    MODELS_ARCHIVE.unlink()


# ---------------------------------------------------------
# Load movie metadata
# ---------------------------------------------------------

@st.cache_data
def load_movies():

    return pd.read_csv(
        MOVIES_PATH
    )


movies_content = load_movies()


# ---------------------------------------------------------
# Load content-based model
# ---------------------------------------------------------

@st.cache_resource
def load_content_model():

    vectorizer = joblib.load(
        MODELS_PATH
        / "tfidf_vectorizer.joblib"
    )

    matrix = load_npz(
        MODELS_PATH
        / "tfidf_matrix.npz"
    )

    return vectorizer, matrix


tfidf_vectorizer, tfidf_matrix = (
    load_content_model()
)


# ---------------------------------------------------------
# Load also-rated model
# ---------------------------------------------------------

@st.cache_resource
def load_also_rated_model():

    matrix = load_npz(
        MODELS_PATH
        / "movie_user_matrix.npz"
    )

    ids = np.load(
        MODELS_PATH
        / "movie_ids_aw.npy"
    )

    index = joblib.load(
        MODELS_PATH
        / "movie_to_index_aw.joblib"
    )

    # Align movie counts with movie IDs

    counts = (
        pd.read_csv(
            MODELS_PATH
            / "movie_user_counts.csv",
            index_col=0
        )["user_count"]
        .reindex(ids)
        .to_numpy()
    )

    if (
        len(counts) != len(ids)
        or np.isnan(counts).any()
    ):

        raise ValueError(
            "Movie user counts could not be aligned "
            "with movie_ids_aw."
        )

    return (
        matrix,
        ids,
        index,
        counts
    )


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
        MODELS_PATH
        / "collaborative_svd.joblib"
    )

    user_index = joblib.load(
        MODELS_PATH
        / "user_to_index.joblib"
    )

    movie_index = joblib.load(
        MODELS_PATH
        / "movie_to_index.joblib"
    )

    users = np.load(
        MODELS_PATH
        / "user_ids.npy"
    )

    movies = np.load(
        MODELS_PATH
        / "movie_ids.npy"
    )

    factors = np.load(
        MODELS_PATH
        / "user_factors.npy"
    )

    return (
        svd,
        user_index,
        movie_index,
        users,
        movies,
        factors
    )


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

def recommend_similar_movies(
    movie_id,
    n=10
):

    movie_matches = movies_content.index[
        movies_content["movieId"] == movie_id
    ]

    if len(movie_matches) == 0:
        return pd.DataFrame()

    movie_index = movie_matches[0]

    movie_vector = tfidf_matrix[
        movie_index
    ]

    similarity_scores = (
        movie_vector @ tfidf_matrix.T
    ).toarray().ravel()

    similar_indices = (
        similarity_scores.argsort()[-n-1:][::-1]
    )

    similar_indices = [
        index
        for index in similar_indices
        if index != movie_index
    ][:n]

    recommendations = movies_content.iloc[
        similar_indices
    ][
        [
            "movieId",
            "title",
            "genres_clean"
        ]
    ].copy()

    recommendations["similarity"] = (
        similarity_scores[similar_indices]
    )

    return recommendations


# ---------------------------------------------------------
# Also-rated recommender
# ---------------------------------------------------------

def recommend_also_rated(
    movie_id,
    n=3
):

    if movie_id not in movie_to_index_aw:
        return pd.DataFrame()

    movie_index = movie_to_index_aw[
        movie_id
    ]

    user_indices = (
        movie_user_matrix_aw[
            movie_index
        ].indices
    )

    related_movies = (
        movie_user_matrix_aw[
            :,
            user_indices
        ]
    )

    cooccurrence_counts = np.asarray(
        related_movies.sum(axis=1)
    ).ravel()

    cooccurrence_counts[
        movie_index
    ] = 0

    selected_movie_count = (
        movie_user_counts_aw[movie_index]
    )

    denominator = np.sqrt(
        selected_movie_count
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

    top_indices = np.argsort(
        similarity_scores
    )[-n:][::-1]

    recommendations = pd.DataFrame({

        "movieId": movie_ids_aw[
            top_indices
        ],

        "also_rated_score": similarity_scores[
            top_indices
        ]

    })

    recommendations = recommendations.merge(
        movies_content[
            [
                "movieId",
                "title",
                "genres_clean"
            ]
        ],
        on="movieId",
        how="left"
    )

    recommendations = recommendations[
        recommendations["movieId"] != movie_id
    ]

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

def recommend_for_user(
    user_id,
    n=3
):

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[
        user_id
    ]

    user_vector = user_factors[
        user_index
    ]

    movie_scores = (
        user_vector
        @ collaborative_svd.components_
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
        ],

        "recommendation_score": movie_scores[
            top_indices
        ]

    })

    recommendations = recommendations.merge(
        movies_content[
            [
                "movieId",
                "title",
                "genres_clean"
            ]
        ],
        on="movieId",
        how="left"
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

# Initial weights of the hybrid model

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

    """
    Normalize recommendation scores using
    rank-based normalization.
    """

    if recommendations.empty:

        return pd.DataFrame(
            columns=[
                "movieId",
                normalized_column
            ]
        )

    result = recommendations[
        [
            "movieId",
            score_column
        ]
    ].copy()

    result = result.dropna(
        subset=[
            "movieId",
            score_column
        ]
    )

    result = result.drop_duplicates(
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
            1
            - result.index / (len(result) - 1)
        )

    return result[
        [
            "movieId",
            normalized_column
        ]
    ]


def recommend_hybrid(
    movie_id,
    user_id,
    n=3,
    candidate_limit=200
):

    """
    Hybrid recommendation model.

    Combines:
    1. Content-based filtering
    2. Collaborative filtering
    3. Also-rated recommendations

    Uses weighted rank-based score fusion.
    """

    # ---------------------------------------------
    # 1. Generate recommendations from each model
    # ---------------------------------------------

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

    # ---------------------------------------------
    # 2. Normalize recommendation scores
    # ---------------------------------------------

    content_scores = (
        normalize_recommendation_scores(
            content_recommendations,
            "similarity",
            "content_score"
        )
    )

    collaborative_scores = (
        normalize_recommendation_scores(
            collaborative_recommendations,
            "recommendation_score",
            "collaborative_score"
        )
    )

    also_rated_scores = (
        normalize_recommendation_scores(
            also_rated_recommendations,
            "also_rated_score",
            "also_rated_score_normalized"
        )
    )

    # ---------------------------------------------
    # 3. Combine candidates from all models
    # ---------------------------------------------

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

    # ---------------------------------------------
    # 4. Replace missing scores with zero
    # ---------------------------------------------

    score_columns = [
        "content_score",
        "collaborative_score",
        "also_rated_score_normalized"
    ]

    hybrid_scores[score_columns] = (
        hybrid_scores[score_columns].fillna(0)
    )

    # ---------------------------------------------
    # 5. Calculate hybrid score
    # ---------------------------------------------

    hybrid_scores["hybrid_score"] = (

        HYBRID_WEIGHTS["content"]
        * hybrid_scores["content_score"]

        + HYBRID_WEIGHTS["collaborative"]
        * hybrid_scores["collaborative_score"]

        + HYBRID_WEIGHTS["also_rated"]
        * hybrid_scores["also_rated_score_normalized"]

    )

    # ---------------------------------------------
    # 6. Exclude selected movie
    # ---------------------------------------------

    hybrid_scores = hybrid_scores[
        hybrid_scores["movieId"] != movie_id
    ]

    # ---------------------------------------------
    # 7. Sort by hybrid score
    # ---------------------------------------------

    hybrid_scores = hybrid_scores.sort_values(
        "hybrid_score",
        ascending=False
    )

    # ---------------------------------------------
    # 8. Add movie metadata
    # ---------------------------------------------

    hybrid_recommendations = hybrid_scores.merge(
        movies_content[
            [
                "movieId",
                "title",
                "genres_clean"
            ]
        ],
        on="movieId",
        how="left"
    )

    hybrid_recommendations = (
        hybrid_recommendations
        .dropna(subset=["title"])
        .head(n)
        .reset_index(drop=True)
    )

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
# Poster loader (OMDb)
# ---------------------------------------------------------

OMDB_API_KEY = "5f8668f1"


@st.cache_data(
    show_spinner=False,
    ttl=60 * 60 * 24 * 7
)
def get_poster_url(title):

    # MovieLens title format:
    # "Matrix, The (1999)"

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

    poster_url = get_poster_url(
        title
    )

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

    recommendations = (
        recommendations.head(3)
    )

    columns = st.columns(
        3,
        gap="medium"
    )

    for index, (_, row) in enumerate(
        recommendations.iterrows()
    ):

        with columns[index]:

            with st.container(border=True):

                title = str(
                    row["title"]
                )

                show_poster(title)

                st.markdown(
                    f'<div class="movie-title">{title}</div>',
                    unsafe_allow_html=True
                )

                genres = row["genres_clean"]

                if (
                    pd.isna(genres)
                    or not genres
                ):

                    genres = "Genre unavailable"

                st.caption(
                    str(genres).replace(
                        "|",
                        " · "
                    )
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


/* =================================
   COLOR PALETTE — COCOA SKY
================================= */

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


/* =================================
   MAIN BACKGROUND
================================= */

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


/* =================================
   TYPOGRAPHY
================================= */

html,
body,
[class*="css"] {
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


/* =================================
   HERO SECTION
================================= */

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


/* =================================
   CINEMA FILM STRIP
================================= */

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
    from {
        transform: translateX(0);
    }
    to {
        transform: translateX(-50%);
    }
}


/* =================================
   MOVIE TITLES AND CAPTIONS
================================= */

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


/* =================================
   SELECTBOX AND DROPDOWN
================================= */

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


/* =================================
   INPUT FIELDS
================================= */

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


/* =================================
   BUTTONS
================================= */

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


/* =================================
   METRICS
================================= */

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


/* =================================
   POSTERS
================================= */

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


/* =================================
   DIVIDERS
================================= */

hr {
    border: 0 !important;
    border-top: 1px solid var(--border) !important;
    opacity: 1;
}


/* =================================
   GENERAL CONTROL TYPOGRAPHY
================================= */

button,
input,
textarea,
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

    # Avatar
    "https://image.tmdb.org/t/p/w500/6FfCtAuVAW8XJjZ7eWeLibRLWTw.jpg",

    # Dune
    "https://schicksalgemeinschaft.files.wordpress.com/2021/09/dune-part-one-poster.jpg",

    # Interstellar
    "https://cdn.mos.cms.futurecdn.net/xFQ8L37EP3ARaoFg8cQYCD.jpg",

    # Guardians of the Galaxy
    "https://images.squarespace-cdn.com/content/v1/571e7cc14c2f859b347c0167/1692714090768-2F0DBCXVMMJNODY75I07/GG.jpeg?format=1000w",

    # The Batman
    "https://resizing.flixster.com/HUwAlW1QAya1vlIePUDv3kdzhIE%3D/ems.cHJkLWVtcy1hc3NldHMvbW92aWVzLzc1OGFlMDI0LTE1ZTEtNDE4ZS04Y2RmLWNjYzcyOWQyZmMyNi5qcGc%3D",

    # Blade Runner 2049
    "https://assets.st-note.com/img/1651745682102-Z98CwJlmQn.jpg?fit=bounds&height=2000&quality=85&width=2000",

    # The Martian
    "https://velociraptor256.wordpress.com/wp-content/uploads/2015/10/martian-poster.jpg",

    # Arrival
    "https://image.tmdb.org/t/p/w500/x2FJsf1ElAgr63Y3PNPtJrcmpoe.jpg",

    # The Grand Budapest Hotel
    "https://filmartgallery.com/cdn/shop/products/The-Grand-Budapest-Hotel-Vintage-Movie-Poster-Original_1024x1024.jpg?v=1771943018",

    # Oppenheimer
    "https://www.tbsnews.net/sites/default/files/styles/infograph/public/images/2022/07/23/oppenheimer.jpg",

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

st.subheader(
    "Choose a movie"
)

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

    selected_movie_id = movies_content.loc[
        movies_content["title"] == selected_movie,
        "movieId"
    ].iloc[0]

    selected_movie_info = movies_content[
        movies_content["movieId"] == selected_movie_id
    ].iloc[0]


    # ---------------------------------------------
    # Selected movie
    # ---------------------------------------------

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

            genres = selected_movie_info[
                "genres_clean"
            ]

            if (
                pd.isna(genres)
                or not genres
            ):

                genres = "Genre unavailable"

            st.caption(
                str(genres).replace(
                    "|",
                    " · "
                )
            )

            st.write(
                "Explore movies with similar content, movies rated "
                "by similar users, and personalized recommendations."
            )


    # ---------------------------------------------
    # Content-based recommendations
    # ---------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-kicker">'
        'Content-based recommendations'
        '</div>',
        unsafe_allow_html=True
    )

    st.header(
        "🍿 Movies You May Like"
    )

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


    # ---------------------------------------------
    # Also-rated recommendations
    # ---------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-kicker">Community behavior</div>',
        unsafe_allow_html=True
    )

    st.header(
        "👥 People Also Rated"
    )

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


    # ---------------------------------------------
    # Personalized recommendations
    # ---------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-kicker">Personalization</div>',
        unsafe_allow_html=True
    )

    st.header(
        "🧠 Recommended For You"
    )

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
        selected_user_id,
        n=3
    )

    display_movie_cards(
        personalized,
        "recommendation_score",
        "Recommendation score"
    )


    # ---------------------------------------------
    # Hybrid recommendations
    # ---------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-kicker">'
        'Hybrid recommendation model'
        '</div>',
        unsafe_allow_html=True
    )

    st.header(
        "✨ Hybrid Recommendations"
    )

    st.caption(
        "Combines content similarity, collaborative filtering, "
        "and community rating patterns into one recommendation list."
    )

    hybrid_recommendations = recommend_hybrid(
        movie_id=selected_movie_id,
        user_id=selected_user_id,
        n=3
    )

    display_movie_cards(
        hybrid_recommendations,
        "hybrid_score",
        "Hybrid score"
    )


else:

    # ---------------------------------------------
    # Welcome section
    # ---------------------------------------------

    st.divider()

    with st.container(border=True):

        st.markdown(
            '<div class="section-kicker">Welcome</div>',
            unsafe_allow_html=True
        )

        st.header(
            "Welcome to ReelMind 👋"
        )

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

    st.header(
        "How ReelMind works"
    )

    col1, col2, col3, col4 = st.columns(
        4,
        gap="medium"
    )

    with col1:

        with st.container(border=True):

            st.subheader(
                "🎯 Similar Movies"
            )

            st.write(
                "Find movies with similar genres and tags "
                "using TF-IDF and cosine similarity."
            )

    with col2:

        with st.container(border=True):

            st.subheader(
                "👥 People Also Rated"
            )

            st.write(
                "Discover movies that are commonly rated "
                "by the same users."
            )

    with col3:

        with st.container(border=True):

            st.subheader(
                "🧠 Personalized"
            )

            st.write(
                "Generate recommendations for a specific "
                "MovieLens user using collaborative filtering."
            )

    with col4:

        with st.container(border=True):

            st.subheader(
                "✨ Hybrid"
            )

            st.write(
                "Combine content-based, collaborative, and "
                "community-based recommendations using "
                "a weighted scoring approach."
            )


# ---------------------------------------------------------
# Model evaluation results
# ---------------------------------------------------------

st.divider()

st.markdown(
    '<div class="section-kicker">Experimental evaluation</div>',
    unsafe_allow_html=True
)

st.header("📊 Model Evaluation")

st.caption(
    "Comparison of recommendation algorithms based on "
    "offline evaluation using the MovieLens dataset."
)

# Experimental results obtained in Google Colab

evaluation_data = {
    "Algorithm": [
        "Content-Based",
        "Collaborative Filtering",
        "Also Rated",
        "Hybrid"
    ],
    "Precision@10": [
        0.002960,
        0.001340,
        0.007420,
        0.004280
    ],
    "Recall@10": [
        0.029600,
        0.013400,
        0.074200,
        0.042800
    ],
    "F1@10": [
        0.005382,
        0.002436,
        0.013491,
        0.007782
    ],
    "NDCG@10": [
        0.020009,
        0.005531,
        0.042599,
        0.022018
    ]
}

evaluation_df = pd.DataFrame(
    evaluation_data
).set_index("Algorithm")

# Experiment configuration

st.subheader("Experiment Configuration")

config_col1, config_col2, config_col3 = st.columns(3)

with config_col1:
    st.metric("Evaluated users", "5,000")

with config_col2:
    st.metric("Recommendation size", "Top-10")

with config_col3:
    st.metric("Relevance threshold", "Rating ≥ 4.0")

# Evaluation metrics table

st.subheader("Evaluation Metrics")

st.dataframe(
    evaluation_df.style.format("{:.6f}").highlight_max(
        axis=0,
        props="background-color: #C5DFEF; color: #493B34;"
    ),
    use_container_width=True
)

# Recall comparison

st.subheader("Recall@10 Comparison")

st.bar_chart(
    evaluation_df[["Recall@10"]],
    use_container_width=True
)

# Best algorithm

best_algorithm = evaluation_df["Recall@10"].idxmax()
best_recall = evaluation_df["Recall@10"].max()

st.success(
    f"Best result by Recall@10: {best_algorithm} "
    f"({best_recall:.4f})"
)

# Evaluation methodology

with st.expander("Evaluation methodology"):

    st.markdown(
        """
        - **Dataset:** MovieLens 32M.
        - **Evaluation sample:** 5,000 users.
        - **Data splitting:** Time-based Leave-One-Out.
        - **Relevance threshold:** Rating ≥ 4.0.
        - **Recommendation size:** K = 10.
        - **Evaluation metrics:** Precision@10, Recall@10,
          F1@10 and NDCG@10.
        """
    )

st.caption(
    "Results are based on an offline experiment. "
    "The evaluation metrics are calculated using one "
    "held-out relevant movie per user."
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
