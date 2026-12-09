import os
import logging
import re
import html
import json
import hashlib
import tempfile
import shutil
import zipfile
from pathlib import Path
import requests
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import gdown
from scipy.sparse import load_npz

st.set_page_config(page_title="ReelMind", page_icon="🎬", layout="wide")
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("reelmind")
startup = st.empty()
startup.info("ReelMind is starting. Loading recommendation models...")
logger.info("ReelMind script started")
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_PATH = PROJECT_DIR / "adaptive_models_v1"
DRIVE_ID = "14UORwcY8A46KFNRKQzp6BqK314_Wgyu2"
ALGORITHMS = ("content", "collaborative", "also_rated")
REQUIRED = set("movies_content.csv tfidf_matrix.npz movie_user_matrix.npz movie_user_counts.npy user_factors.npy movie_factors.npy user_ids.npy movie_ids.npy user_to_index.joblib movie_to_index.joblib seen_movie_indices.npy seen_movie_indptr.npy user_interaction_counts.npy anchor_movie_indices.npy adaptive_parameters.json reelmind_adaptive_evaluation_results.csv".split())

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def verify(path):
    logger.info("Verifying artifacts in %s", path)
    manifest = json.loads((path / "deployment_manifest.json").read_text())
    if manifest["model_version"] != "adaptive_v1":
        raise ValueError("Unexpected model version")
    if {x["filename"] for x in manifest["files"]} != REQUIRED:
        raise ValueError("Unexpected artifact list")
    for x in manifest["files"]:
        p = path / x["filename"]
        logger.info("Verifying %s", p.name)
        if p.stat().st_size != x["size_bytes"] or sha256(p) != x["sha256"]:
            raise ValueError(f"Invalid artifact: {p.name}")

@st.cache_resource(show_spinner="Loading ReelMind models...")
def load_models():
    logger.info("Initializing models")
    try:
        verify(MODELS_PATH)
    except (OSError, ValueError, KeyError):
        with tempfile.TemporaryDirectory(dir=PROJECT_DIR) as tmp:
            tmp = Path(tmp)
            archive = tmp / "models.zip"
            if not gdown.download(id=DRIVE_ID, output=str(archive), quiet=False):
                raise RuntimeError("Model download failed. Check Google Drive access.")
            logger.info("Download complete; checking ZIP")
            with zipfile.ZipFile(archive) as z:
                expected = {"models/" + n for n in REQUIRED | {"deployment_manifest.json"}}
                if set(z.namelist()) != expected or z.testzip() is not None:
                    raise ValueError("Invalid model archive")
                logger.info("Extracting ZIP")
                z.extractall(tmp)
            verify(tmp / "models")
            if MODELS_PATH.exists():
                shutil.rmtree(MODELS_PATH)
            shutil.move(str(tmp / "models"), str(MODELS_PATH))
    p = MODELS_PATH
    def arr(name):
        return np.load(p / name, mmap_mode="r", allow_pickle=False)
    logger.info("Loading metadata and model arrays")
    movies = pd.read_csv(p / "movies_content.csv")
    ids = arr("movie_ids.npy")
    users = arr("user_ids.npy")
    tfidf = load_npz(p / "tfidf_matrix.npz").tocsr()
    logger.info("Loading behavioral matrix")
    behavior = load_npz(p / "movie_user_matrix.npz").tocsr()
    uf, mf = arr("user_factors.npy"), arr("movie_factors.npy")
    seen, ptr = arr("seen_movie_indices.npy"), arr("seen_movie_indptr.npy")
    counts, activity = arr("movie_user_counts.npy"), arr("user_interaction_counts.npy")
    anchors = arr("anchor_movie_indices.npy")
    assert np.array_equal(movies.movieId.to_numpy(), ids)
    assert behavior.shape == (len(ids), len(users))
    assert tfidf.shape[0] == len(ids) and mf.shape[0] == len(ids)
    assert uf.shape == (len(users), mf.shape[1])
    assert len(ptr) == len(users)+1 and ptr[-1] == len(seen)
    assert np.array_equal(np.diff(ptr), activity)
    assert len(anchors) == len(users) and len(counts) == len(ids)
    logger.info("Model dimensions verified; loading parameters and mappings")
    return (movies, ids, users, tfidf, behavior, uf, mf, seen, ptr,
            counts.astype(np.float64), activity, anchors,
            joblib.load(p / "user_to_index.joblib"),
            json.loads((p / "adaptive_parameters.json").read_text()),
            pd.read_csv(p / "reelmind_adaptive_evaluation_results.csv"))

try:
    (movies_content, movie_ids, user_ids, tfidf_matrix, movie_user_matrix,
     user_factors, movie_factors, seen_indices, seen_ptr, movie_counts,
     activity_counts, anchors, user_to_index, parameters, evaluation_df) = load_models()
except Exception as exc:
    logger.exception("Model initialization failed")
    startup.empty()
    st.error(f"Unable to load ReelMind: {exc}")
    st.exception(exc)
    st.stop()

logger.info("Models loaded successfully")
startup.success("Models loaded. Preparing interface...")

LIMIT = int(parameters["candidate_limit"])
K = int(parameters["k"])

def weights_array(value):
    if isinstance(value, dict):
        value = [value[k] for k in ALGORITHMS]
    w = np.asarray(value, dtype=np.float32)
    if w.shape != (3,) or np.any(w < 0) or not np.isclose(w.sum(), 1):
        raise ValueError("Invalid hybrid weights")
    return w

def activity_group(n):
    return "G1" if n <= 75 else "G2" if n <= 126 else "G3" if n <= 251 else "G4"

def select_top(scores, excluded, positive=False, limit=LIMIT):
    scores = np.asarray(scores, dtype=np.float32).ravel().copy()
    scores[excluded] = -np.inf
    valid = np.isfinite(scores)
    if positive:
        valid &= scores > 0
    idx = np.flatnonzero(valid)
    idx = idx[np.lexsort((idx, -scores[idx]))[:limit]]
    return idx, scores[idx]

def content(anchor, excluded):
    if anchor < 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    return select_top((tfidf_matrix @ tfidf_matrix[anchor].T).toarray().ravel(), excluded, True)

def also_rated(anchor, excluded):
    if anchor < 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.int32)
    v = np.zeros(len(user_ids), dtype=np.float32)
    v[movie_user_matrix.indices[movie_user_matrix.indptr[anchor]:movie_user_matrix.indptr[anchor+1]]] = 1
    shared = (movie_user_matrix @ v).astype(np.float64)
    denom = np.sqrt(movie_counts * movie_counts[anchor])
    scores = np.divide(shared, denom, out=np.zeros_like(shared), where=denom > 0)
    idx, scores = select_top(scores, excluded, True)
    return idx, scores, shared[idx].astype(np.int32)

def collaborative(u, excluded):
    return select_top(movie_factors @ user_factors[u], excluded)

def frame(indices, scores, column):
    df = movies_content.iloc[indices].copy()
    df[column] = scores
    return df

def hybrid(candidates, weights, beta):
    cb, cf, ar = candidates
    union = np.unique(np.concatenate([cb[0], cf[0], ar[0]]))
    ranks = np.zeros((len(union), 3), dtype=np.float32)
    shared = np.zeros(len(union), dtype=np.int32)
    for j, candidate in enumerate(candidates):
        pos = np.searchsorted(union, candidate[0])
        ranks[pos, j] = (LIMIT - np.arange(len(pos))) / LIMIT
        if j == 2:
            shared[pos] = candidate[2]
    q = shared / (shared + beta) if beta > 0 else np.ones(len(union))
    scores = ranks[:,0]*weights[0] + ranks[:,1]*weights[1] + ranks[:,2]*weights[2]*q
    order = np.argsort(-scores, kind="stable")
    order = order[scores[order] > 0][:K]
    df = frame(union[order], scores[order], "hybrid_score")
    df["shared_users"] = shared[order]
    df["reliability"] = q[order]
    return df

OMDB_API_KEY = os.getenv("OMDB_API_KEY", "")


def normalize_movie_title(title):

    match = re.match(
        r"^(.*), (The|A|An)$",
        title.strip(),
        flags=re.IGNORECASE
    )

    if match:
        return f"{match.group(2)} {match.group(1)}"

    return title.strip()


def normalize_for_comparison(title):

    title = title.casefold()

    return re.sub(r"[\W_]+", "", title)


@st.cache_data(
    show_spinner=False,
    ttl=60 * 60 * 24 * 7,
    max_entries=5000
)
def fetch_poster(title):

    if not OMDB_API_KEY:
        raise LookupError("OMDb API key is missing")

    # Extract release year
    year_match = re.search(
        r"\((\d{4})\)\s*$",
        title
    )

    year = (
        year_match.group(1)
        if year_match
        else None
    )

    # Remove release year
    title_without_year = re.sub(
        r"\s*\(\d{4}\)\s*$",
        "",
        title
    ).strip()

    # Extract alternative titles
    alternative_titles = re.findall(
        r"\(([^()]+)\)",
        title_without_year
    )

    # Extract main title
    main_title = re.sub(
        r"\s*\([^()]*\)",
        "",
        title_without_year
    ).strip()

    main_title = normalize_movie_title(main_title)

    titles = [main_title]

    # Alternative title without sequel number before colon
    simplified_title = re.sub(
        r"\s+\d+\s*:",
        ":",
        main_title
    ).strip()

    if simplified_title not in titles:
        titles.append(simplified_title)

    # Prepare search attempts
    search_attempts = []

    if year:
        for name in titles:
            search_attempts.append((name, year))

    for name in titles:
        search_attempts.append((name, None))

    valid_titles = {
        normalize_for_comparison(name)
        for name in titles
    }

    for search_title, search_year in search_attempts:

        params = {
            "apikey": OMDB_API_KEY,
            "t": search_title
        }

        if search_year:
            params["y"] = search_year

        try:

            response = requests.get(
                "https://www.omdbapi.com/",
                params=params,
                timeout=10
            )

            response.raise_for_status()

            data = response.json()

            if data.get("Response") != "True":

                error = data.get("Error", "Unknown error")

                logger.info(
                    "OMDb: %s — %s",
                    search_title,
                    error
                )

                if any(
                    word in error.lower()
                    for word in (
                        "limit",
                        "api key",
                        "unauthorized"
                    )
                ):
                    raise LookupError(error)

                continue

            # Verify movie title
            found_title = normalize_for_comparison(
                data.get("Title", "")
            )

            if found_title not in valid_titles:
                continue

            # Verify release year
            found_year = re.search(
                r"\d{4}",
                str(data.get("Year", ""))
            )

            if year and (
                not found_year
                or found_year.group() != year
            ):
                continue

            poster = data.get("Poster")

            if poster and poster.startswith(
                ("https://", "http://")
            ):
                return poster

        except (
            requests.RequestException,
            ValueError
        ) as exc:

            logger.warning(
                "Poster request failed for %s: %s",
                search_title,
                type(exc).__name__
            )

    raise LookupError("Poster not found")


@st.cache_data(
    show_spinner=False,
    ttl=60 * 15,
    max_entries=5000
)
def get_poster_url(title):

    try:
        return fetch_poster(title)

    except LookupError as exc:

        logger.info(
            "Poster unavailable for %s: %s",
            title,
            exc
        )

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
                    f'<div class="movie-title">{html.escape(title)}</div>',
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



# Movie discovery and personalized recommendations
st.subheader("Choose a movie")
logger.info("Preparing movie selector")
movie_labels = movies_content["title"].astype(str).tolist()
options = sorted(range(len(movie_ids)), key=lambda i: movie_labels[i].casefold())
selected = st.selectbox("Search or select a movie", options, index=None,
    format_func=lambda i: movie_labels[i])
if selected is not None:
    st.divider()
    with st.container(border=True):
        a,b = st.columns([1,3])
        with a: show_poster(str(movies_content.iloc[selected]["title"]))
        with b:
            st.header(str(movies_content.iloc[selected]["title"]))
            st.caption(str(movies_content.iloc[selected]["genres_clean"]).replace("|", " · "))
    excluded = np.array([selected], dtype=np.int32)
    st.divider()
    st.header("🍿 Movies You May Like")
    st.caption("Content similarity to the selected movie.")
    idx, scores = content(selected, excluded)
    display_movie_cards(frame(idx,scores,"similarity"), "similarity", "Similarity")
    st.divider()
    st.header("👥 People Also Rated")
    st.caption("Movies rated by users who also rated the selected movie, ranked by behavioral affinity.")
    idx,scores,shared = also_rated(selected, excluded)
    display_movie_cards(frame(idx,scores,"affinity"), "affinity", "Affinity")
else:
    st.info("Choose a movie to explore similar titles, or select a MovieLens user below.")

st.divider()
st.header("🧠 Recommended For You")
st.caption("Personalized recommendations based on the selected MovieLens user’s training history and latent factors. Previously rated training movies are excluded.")
uid = st.number_input("MovieLens User ID", min_value=int(user_ids.min()), max_value=int(user_ids.max()), value=int(user_ids[0]), step=1)
u = user_to_index.get(int(uid))
if u is None:
    st.warning("This user is not available in the trained dataset.")
else:
    n = int(activity_counts[u]); group = activity_group(n); anchor = int(anchors[u])
    seen = seen_indices[seen_ptr[u]:seen_ptr[u+1]]
    cb, cf, ar = content(anchor, seen), collaborative(u, seen), also_rated(anchor, seen)
    display_movie_cards(frame(*cf, "recommendation_score"), "recommendation_score", "Model score")
    st.divider()
    st.header("✨ Original Hybrid Recommendations")
    st.caption("Combines content, collaborative and behavioral rankings using fixed weights and the user’s training-history anchor.")
    original = weights_array(parameters["original_weights"])
    st.write("History anchor:", str(movies_content.iloc[anchor]["title"]) if anchor >= 0 else "Unavailable")
    st.caption("Fixed algorithm weights")
    weight_cols = st.columns(3)
    for col, label, weight in zip(weight_cols, ("Content-Based", "Collaborative Filtering", "Also Rated"), original):
        col.metric(label, f"{weight:.0%}")
    display_movie_cards(hybrid((cb,cf,ar), original, 0), "hybrid_score", "Hybrid score")
    st.divider()
    st.header("🎯 Two-Level Adaptive Hybrid")
    st.caption("Personalized using the training-history anchor, activity-dependent weights and behavioral reliability.")
    w = weights_array(parameters["activity_weights"][group])
    beta = float(parameters["two_level_adaptive_beta"])
    cols = st.columns(3)
    cols[0].metric("Activity group", group)
    cols[1].metric("Training interactions", f"{n:,}")
    cols[2].metric("Reliability parameter β", f"{beta:g}")
    st.write("History anchor:", str(movies_content.iloc[anchor]["title"]) if anchor >= 0 else "Unavailable")
    st.caption("The manually selected movie does not change this personalized anchor.")
    st.caption(f"Adaptive algorithm weights for {group}")
    weight_cols = st.columns(3)
    for col, label, weight in zip(weight_cols, ("Content-Based", "Collaborative Filtering", "Also Rated"), w):
        col.metric(label, f"{weight:.0%}")
    result = hybrid((cb,cf,ar),w,beta)
    display_movie_cards(result,"hybrid_score","Adaptive score")
    with st.expander("Behavioral reliability details"):
        st.caption("Shared users rated both the history anchor and the candidate movie. Reliability = n / (n + β). It scales only the Also Rated contribution. A zero count here can also mean the movie was absent from the Also Rated candidate list.")
        details = result[["title", "shared_users", "reliability", "hybrid_score"]].rename(columns={
            "title": "Movie", "shared_users": "Shared users",
            "reliability": "Reliability", "hybrid_score": "Adaptive score"
        })
        st.dataframe(details, hide_index=True, column_config={
            "Reliability": st.column_config.NumberColumn(format="%.4f"),
            "Adaptive score": st.column_config.NumberColumn(format="%.4f")
        })

st.divider()
st.header("📊 Model Evaluation")
st.caption("Offline test results from Google Colab. No evaluation is computed on Render.")
a,b,c = st.columns(3)
a.metric("Test sample", "5,000")
b.metric("Relevant test targets", "2,886")
c.metric("Recommendation size", "Top-10")
st.dataframe(evaluation_df.set_index("Algorithm").style.format("{:.6f}").highlight_max(axis=0, props="background-color: #C5DFEF; color: #493B34;"), use_container_width=True)
with st.expander("Evaluation methodology"):
    st.markdown("""- Dataset: MovieLens 32M.
- Temporal Leave-Two-Out; separate validation and test samples.
- Relevance threshold: rating ≥ 4.0.
- Metrics averaged over 2,886 users with relevant test targets.
- Candidate limit: 200 per base algorithm; K = 10.
- Adaptive parameters fixed before test evaluation.
- Two-Level Adaptive Hybrid achieved the highest observed NDCG@10; superiority over the other hybrid methods was not statistically established.""")
st.divider()
st.markdown(
    '<div style="text-align: center; color: var(--muted); font-size: 0.875rem;">'
    'ReelMind was made with ♥️ by Kulinich Anastasiia © 2026</div>',
    unsafe_allow_html=True,
)

startup.empty()
logger.info("ReelMind interface rendered successfully")