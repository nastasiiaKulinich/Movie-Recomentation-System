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
        return (
        movies,
        ids,
        users,
        tfidf,
        behavior,
        uf,
        mf,
        seen,
        ptr,
        counts.astype(np.float64),
        activity,
        anchors,
        joblib.load(p / "user_to_index.joblib"),
        json.loads(
            (p / "adaptive_parameters.json").read_text()
        ),
        pd.read_csv(
            p / "reelmind_adaptive_evaluation_results.csv"
        )
    )
