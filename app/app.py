
# Build a clean Streamlit movie recommendation application

# Import the libraries needed by the application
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
    page_title="CineMatch",
    page_icon="🎬",
    layout="wide"
)


# ---------------------------------------------------------
# Project paths and model downloads
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MOVIES_PATH = PROJECT_DIR / "data" / "processed" / "movies_content.csv"

if not MOVIES_PATH.exists():
    MOVIES_PATH.parent.mkdir(parents=True, exist_ok=True)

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
    return pd.read_csv(
        PROJECT_DIR / "data" / "processed" / "movies_content.csv"
    )


movies_content = load_movies()


# ---------------------------------------------------------
# Load content-based model
# ---------------------------------------------------------

@st.cache_resource
def load_content_model():

    vectorizer = joblib.load(
        PROJECT_DIR / "models" / "tfidf_vectorizer.joblib"
    )

    matrix = load_npz(
        PROJECT_DIR / "models" / "tfidf_matrix.npz"
    )

    return vectorizer, matrix


tfidf_vectorizer, tfidf_matrix = load_content_model()


# ---------------------------------------------------------
# Load also-rated model
# ---------------------------------------------------------

@st.cache_resource
def load_also_rated_model():

    matrix = load_npz(
        PROJECT_DIR / "models" / "movie_user_matrix.npz"
    )

    ids = np.load(
        PROJECT_DIR / "models" / "movie_ids_aw.npy"
    )

    index = joblib.load(
        PROJECT_DIR / "models" / "movie_to_index_aw.joblib"
    )

    # Align movie counts with movie IDs
    counts = (
        pd.read_csv(
            PROJECT_DIR / "models" / "movie_user_counts.csv",
            index_col=0
        )["user_count"]
        .reindex(ids)
        .to_numpy()
    )

    # Validate model data
    if matrix.shape[0] != len(ids):
        raise ValueError(
            "The number of movie IDs does not match the matrix rows."
        )

    if len(counts) != len(ids) or np.isnan(counts).any():
        raise ValueError(
            "Movie user counts could not be aligned with movie_ids_aw."
        )

    if np.any(counts < 0):
        raise ValueError(
            "Movie user counts cannot contain negative values."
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
        PROJECT_DIR / "models" / "collaborative_svd.joblib"
    )

    user_index = joblib.load(
        PROJECT_DIR / "models" / "user_to_index.joblib"
    )

    movie_index = joblib.load(
        PROJECT_DIR / "models" / "movie_to_index.joblib"
    )

    users = np.load(
        PROJECT_DIR / "models" / "user_ids.npy"
    )

    movies = np.load(
        PROJECT_DIR / "models" / "movie_ids.npy"
    )

    factors = np.load(
        PROJECT_DIR / "models" / "user_factors.npy"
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

def recommend_similar_movies(movie_id, n=10):

    movie_index = movies_content.index[
        movies_content["movieId"] == movie_id
    ][0]

    movie_vector = tfidf_matrix[movie_index]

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
        ["movieId", "title", "genres_clean"]
    ].copy()

    recommendations["similarity"] = (
        similarity_scores[similar_indices]
    )

    return recommendations


# ---------------------------------------------------------
# Also-rated recommender
# ---------------------------------------------------------

def recommend_also_rated(movie_id, n=3):

    if movie_id not in movie_to_index_aw:
        return pd.DataFrame()

    movie_index = movie_to_index_aw[movie_id]

    # Find users who rated the selected movie
    user_indices = movie_user_matrix_aw[
        movie_index
    ].indices

    # Find how many of those users rated each movie
    related_movies = movie_user_matrix_aw[
        :,
        user_indices
    ]

    cooccurrence_counts = np.asarray(
        related_movies.sum(axis=1)
    ).ravel()

    # Exclude the selected movie
    cooccurrence_counts[movie_index] = 0

    selected_movie_count = (
        movie_user_counts_aw[movie_index]
    )

    # Avoid division by zero
    denominators = np.sqrt(
        selected_movie_count * movie_user_counts_aw
    )

    similarity_scores = np.divide(
        cooccurrence_counts,
        denominators,
        out=np.zeros_like(
            cooccurrence_counts,
            dtype=float
        ),
        where=denominators > 0
    )

    # Validate similarity values
    similarity_scores = np.clip(
        similarity_scores,
        0.0,
        1.0
    )

    # Select top recommendations
    top_indices = np.argsort(
        similarity_scores
    )[-n:][::-1]

    recommendations = pd.DataFrame({
        "movieId": movie_ids_aw[top_indices],
        "also_rated_score": similarity_scores[
            top_indices
        ]
    })

    recommendations = recommendations.merge(
        movies_content[
            ["movieId", "title", "genres_clean"]
        ],
        on="movieId",
        how="left"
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
# Personalized recommender
# ---------------------------------------------------------

def recommend_for_user(user_id, n=3):

    if user_id not in user_to_index:
        return pd.DataFrame()

    user_index = user_to_index[user_id]

    user_vector = user_factors[user_index]

    movie_scores = (
        user_vector @ collaborative_svd.components_
    )

    ranked_indices = np.argsort(
        movie_scores
    )[::-1]

    top_indices = ranked_indices[:n]

    recommendations = pd.DataFrame({
        "movieId": movie_ids[top_indices],
        "recommendation_score": movie_scores[
            top_indices
        ]
    })

    recommendations = recommendations.merge(
        movies_content[
            ["movieId", "title", "genres_clean"]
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
# Poster loader (OMDb)
# ---------------------------------------------------------

# Store your OMDb key in Streamlit Secrets or an environment variable
def get_omdb_api_key():

    try:
        key = st.secrets.get("OMDB_API_KEY", "")
    except Exception:
        key = ""

    return key


@st.cache_data(show_spinner=False, ttl=60 * 60 * 24 * 7)
def get_poster_url(title):

    api_key = get_omdb_api_key()

    if not api_key:
        return None

    # MovieLens title format: "Matrix, The (1999)"
    year_match = re.search(r"\((\d{4})\)\s*$", title)
    year = year_match.group(1) if year_match else None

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
        "apikey": api_key,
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

    except (requests.RequestException, ValueError):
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
            '<div class="poster-placeholder">'
            '🎬<br>Poster unavailable'
            '</div>',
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
        st.info("No recommendations available.")
        return

    recommendations = recommendations.head(3)

    columns = st.columns(3, gap="medium")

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

    selected_movie_id = movies_content.loc[
        movies_content["title"] == selected_movie,
        "movieId"
    ].iloc[0]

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
            show_poster(selected_movie_info["title"])

        with info_col:

            st.markdown(
                '<div class="section-kicker">Selected movie</div>',
                unsafe_allow_html=True
            )

            st.header(selected_movie_info["title"])

            genres = selected_movie_info["genres_clean"]

            if pd.isna(genres) or not genres:
                genres = "Genre unavailable"

            st.caption(
                str(genres).replace("|", " · ")
            )

            st.write(
                "Explore movies with similar content, movies rated by similar "
                "users, and personalized recommendations."
            )


    # Similar movies

    st.divider()

    st.markdown(
        '<div class="section-kicker">Content-based recommendations</div>',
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


    # Also rated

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
        selected_user_id,
        n=3
    )

    display_movie_cards(
        personalized,
        "recommendation_score",
        "Recommendation score"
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
            'Choose a movie above to discover three recommendations from '
            'each recommendation engine.'
            '</div>',
            unsafe_allow_html=True
        )


    st.divider()

    st.markdown(
        '<div class="section-kicker">Recommendation engines</div>',
        unsafe_allow_html=True
    )

    st.header("How ReelMind works")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        with st.container(border=True):
            st.subheader("🎯 Similar Movies")
            st.write(
                "Find movies with similar genres and tags using "
                "TF-IDF and cosine similarity."
            )

    with col2:
        with st.container(border=True):
            st.subheader("👥 People Also Rated")
            st.write(
                "Discover movies that are commonly rated by the "
                "same users."
            )

    with col3:
        with st.container(border=True):
            st.subheader("🧠 Personalized")
            st.write(
                "Generate recommendations for a specific MovieLens "
                "user using collaborative filtering."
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
