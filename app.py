import ast
import base64
import html
import os
import pickle
import re

import numpy as np
import pandas as pd
import requests
import streamlit as st

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="CineMatch — Movie Discovery & Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CONSTANTS & DATA PATHS (Preserved)
# ============================================================
LOCAL_BG_PATH = "background_image.png"

GDRIVE_FILES = {
    "phase1_csv": "156oCPFhOYvGYb8uFiZ66iipS6leJGlY1",
    "phase2_csv": "1ymrSogLEUqSa16NH4fhMrt-bcDCXb1XQ",
    "faiss_index": "1uHdkFkK6x77XhpnF0nlldC-AFYBx-IzX",
    "tfidf_npy": "1e2QAOXKhQ09U9E2HJgejcKLqv-sFH1So",
}

P1_LOCAL_PATH = "data/phase1.csv"
P2_LOCAL_PATH = "data/phase2.csv"
FAISS_LOCAL_PATH = "data/faiss_index.bin"
NPY_LOCAL_PATH = "data/tfidf_normalized.npy"

try:
    OMDB_API_KEY = st.secrets["OMDB_KEY"]
except Exception:
    OMDB_API_KEY = "11880d33"

TMDB_IMG = "https://image.tmdb.org/t/p/w500"
TMDB_BACKDROP = "https://image.tmdb.org/t/p/w1280"
PLACEHOLDER = "https://placehold.co/500x750/121A29/94A3B8?text=No+Poster"


# ============================================================
# BACKEND HELPERS & RECOMMENDATION ENGINE (Preserved)
# ============================================================
def get_base64_image(image_path: str):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode("utf-8")
    return None


def extract_gdrive_id(link_or_id: str):
    if not link_or_id or "PASTE_YOUR_" in link_or_id:
        return None
    match = re.search(r"/d/([a-zA-Z0-9_-]+)", link_or_id)
    if match:
        return match.group(1)
    match_param = re.search(r"id=([a-zA-Z0-9_-]+)", link_or_id)
    if match_param:
        return match_param.group(1)
    return link_or_id.strip()


def ensure_file_exists(local_path, gdrive_key, alternative_paths=None):
    if alternative_paths is None:
        alternative_paths = []
    if os.path.exists(local_path):
        return local_path
    for alt in alternative_paths:
        if os.path.exists(alt):
            return alt

    raw_val = GDRIVE_FILES.get(gdrive_key, "")
    file_id = extract_gdrive_id(raw_val)

    if file_id:
        os.makedirs(os.path.dirname(local_path), exist_ok=True)
        try:
            import gdown

            with st.spinner(f"Downloading required dataset ({os.path.basename(local_path)})..."):
                gdown.download(id=file_id, output=local_path, quiet=False)
            if os.path.exists(local_path):
                return local_path
        except Exception as e:
            st.sidebar.error(f"Download failed for {gdrive_key}: {e}")

    return None


@st.cache_data(show_spinner=False)
def load_p1():
    try:
        p1_path = ensure_file_exists(
            P1_LOCAL_PATH,
            "phase1_csv",
            ["phase1/tmdb_preprocessed.csv", "phase1/tmdb_features.csv", "phase1.csv"],
        )
        if not p1_path:
            return None, None, False

        df = pd.read_csv(p1_path)

        df["title"] = df["title"].fillna("") if "title" in df.columns else ""
        if "tags" in df.columns:
            df["tags"] = df["tags"].fillna("")
        elif "overview" in df.columns:
            df["tags"] = df["overview"].fillna("")
        else:
            df["tags"] = ""

        if "release_year" not in df.columns and "release_date" in df.columns:
            df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
        if "weighted_rating" not in df.columns and "vote_average" in df.columns:
            df["weighted_rating"] = df["vote_average"]
        if "movie_id" not in df.columns and "id" in df.columns:
            df["movie_id"] = df["id"]

        def parse_list(x):
            try:
                return ast.literal_eval(str(x))
            except Exception:
                return []

        if "genres" in df.columns:
            df["genres"] = df["genres"].apply(parse_list)
        else:
            df["genres"] = [[] for _ in range(len(df))]

        sim = None
        for pkl_path in ["data/cosine_sim.pkl", "cosine_sim.pkl", "phase1/movie_df.pkl"]:
            if os.path.exists(pkl_path):
                try:
                    with open(pkl_path, "rb") as f:
                        sim = pickle.load(f)
                    if isinstance(sim, pd.DataFrame):
                        sim = None
                    else:
                        break
                except Exception:
                    sim = None

        if sim is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity

            tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
            matrix = tfidf.fit_transform(df["tags"])
            sim = cosine_similarity(matrix, matrix)
            os.makedirs("data", exist_ok=True)
            with open("data/cosine_sim.pkl", "wb") as f:
                pickle.dump(sim, f)

        return df, sim, True
    except Exception as e:
        st.sidebar.error(f"P1 Error: {e}")
        return None, None, False


@st.cache_data(show_spinner=False)
def load_p2():
    try:
        p2_path = ensure_file_exists(
            P2_LOCAL_PATH,
            "phase2_csv",
            ["phase2/data/tmdb_phase2_features.csv", "phase2.csv"],
        )
        if not p2_path:
            return None, False

        df = pd.read_csv(p2_path)
        df["title"] = df["title"].fillna("")
        if "tags" in df.columns:
            df["tags"] = df["tags"].fillna("")
        elif "overview" in df.columns:
            df["tags"] = df["overview"].fillna("")

        def parse_list(x):
            try:
                return ast.literal_eval(str(x))
            except Exception:
                return []

        if "genres_list" in df.columns:
            df["genres_list"] = df["genres_list"].apply(parse_list)
        elif "genres" in df.columns:
            df["genres_list"] = df["genres"].apply(parse_list)
        else:
            df["genres_list"] = [[] for _ in range(len(df))]

        return df, True
    except Exception as e:
        st.sidebar.error(f"P2 Error: {e}")
        return None, False


@st.cache_resource(show_spinner=False)
def load_faiss():
    try:
        import faiss

        faiss_path = ensure_file_exists(
            FAISS_LOCAL_PATH,
            "faiss_index",
            ["phase2/data/faiss_index.bin", "faiss_index.bin"],
        )
        npy_path = ensure_file_exists(
            NPY_LOCAL_PATH,
            "tfidf_npy",
            ["phase2/data/tfidf_normalized.npy", "tfidf_normalized.npy"],
        )

        if not faiss_path or not npy_path:
            return None, None, False

        fi = faiss.read_index(faiss_path)
        fn = np.load(npy_path)
        return fi, fn, True
    except Exception as e:
        st.sidebar.error(f"FAISS Error: {e}")
        return None, None, False


@st.cache_data(show_spinner=False, max_entries=500)
def poster_p2(path):
    if path and str(path) not in ["nan", "", "None"]:
        return TMDB_IMG + str(path)
    return PLACEHOLDER


@st.cache_data(show_spinner=False, max_entries=500)
def poster_p1(title, year=""):
    if not OMDB_API_KEY or OMDB_API_KEY == "11880d33":
        return PLACEHOLDER
    try:
        url = f"http://www.omdbapi.com/?t={requests.utils.quote(str(title))}&y={year}&apikey={OMDB_API_KEY}"
        r = requests.get(url, timeout=3)
        if r.status_code == 200:
            p = r.json().get("Poster", "")
            if p and p != "N/A":
                return p
    except Exception:
        pass
    return PLACEHOLDER


def rec_p1(title, n, year_range, df, sim):
    m = df[df["title"].astype(str).str.strip().str.lower() == title.strip().lower()]
    if m.empty:
        return pd.DataFrame(), None
    idx = m.index[0]

    scores = sorted(list(enumerate(sim[idx])), key=lambda x: x[1], reverse=True)[1 : n * 5 + 1]
    inds = [i[0] for i in scores]
    res = df.iloc[inds].copy()
    res["similarity"] = [round(s[1], 3) for s in scores]

    if "release_year" in res.columns:
        res = res[(res["release_year"] >= year_range[0]) & (res["release_year"] <= year_range[1])]
    res = res.head(n)

    res["poster"] = res.apply(
        lambda r: poster_p1(
            r["title"],
            str(int(r["release_year"])) if "release_year" in r and pd.notna(r["release_year"]) else "",
        ),
        axis=1,
    )
    return res, df.iloc[idx]


def rec_p2(title, n, min_votes, year_range, df, idx_faiss, norm):
    m = df[df["title"].astype(str).str.strip().str.lower() == title.strip().lower()]
    if m.empty:
        return pd.DataFrame(), None
    midx = m.index[0]

    if idx_faiss is not None and norm is not None:
        qv = norm[midx : midx + 1].astype("float32")
        dists, inds = idx_faiss.search(qv, min(200, idx_faiss.ntotal))
        valid_inds = [i for i in inds[0] if i != midx and 0 <= i < len(df)]
        valid_dists = [raw_d for raw_i, raw_d in zip(inds[0], dists[0]) if raw_i != midx and 0 <= raw_i < len(df)]

        res = df.iloc[valid_inds].copy()
        res["similarity"] = [round(float(d), 3) for d in valid_dists[: len(res)]]
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim

        tfidf = TfidfVectorizer(max_features=5000, stop_words="english")
        matrix = tfidf.fit_transform(df["tags"])
        qv = matrix[midx]
        sims = cos_sim(qv, matrix).flatten()
        sims[midx] = 0
        top_inds = sims.argsort()[::-1][:200]

        res = df.iloc[top_inds].copy()
        res["similarity"] = [round(float(sims[i]), 3) for i in top_inds]

    if "release_date" in res.columns:
        res["year"] = pd.to_datetime(res["release_date"], errors="coerce").dt.year
    elif "release_year" in res.columns:
        res["year"] = res["release_year"]
    else:
        res["year"] = 2000

    if "vote_count" in res.columns:
        filtered_res = res[
            (res["vote_count"] >= min_votes)
            & (res["year"] >= year_range[0])
            & (res["year"] <= year_range[1])
        ]
        if len(filtered_res) == 0:
            filtered_res = res[(res["year"] >= year_range[0]) & (res["year"] <= year_range[1])]
        res = filtered_res
    else:
        res = res[(res["year"] >= year_range[0]) & (res["year"] <= year_range[1])]

    if len(res) > 0:
        mv = res["vote_count"].max() if "vote_count" in res.columns and len(res) > 0 else 1
        vc = res["vote_count"] if "vote_count" in res.columns else 1
        res["final_score"] = res["similarity"] * 0.7 + vc / max(mv, 1) * 0.3
        res = res.sort_values("final_score", ascending=False).head(n).reset_index(drop=True)
        res["poster"] = res["poster_path"].apply(poster_p2) if "poster_path" in res.columns else PLACEHOLDER

    return res, df.iloc[midx]


# ============================================================
# DESIGN SYSTEM & CSS INJECTION
# ============================================================
def inject_design_system():
    """Inject the CineMatch dark cinematic design system CSS."""
    bg_b64 = get_base64_image(LOCAL_BG_PATH)
    if bg_b64:
        ext = LOCAL_BG_PATH.split(".")[-1].lower()
        mime = "image/jpeg" if ext in ["jpg", "jpeg"] else "image/png"
        bg_url = f"data:{mime};base64,{bg_b64}"
    else:
        bg_url = "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=1920&q=80"

    st.markdown(
        f"""
        <style>
            @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

            :root {{
                --bg-main: #0B0F19;
                --bg-secondary: #121A29;
                --bg-card: #1E293B;
                --accent: #F59E0B;
                --accent-hover: #D97706;
                --text-primary: #F8FAFC;
                --text-secondary: #94A3B8;
                --success: #22C55E;
                --border-subtle: rgba(148, 163, 184, 0.16);
            }}

            html, body, .stApp {{
                font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
                background-color: var(--bg-main) !important;
                color: var(--text-primary) !important;
                overflow-x: hidden;
            }}

            .stApp {{
                background:
                    radial-gradient(circle at 85% 10%, rgba(245, 158, 11, 0.08), transparent 40%),
                    radial-gradient(circle at 15% 85%, rgba(30, 41, 59, 0.55), transparent 50%),
                    linear-gradient(180deg, rgba(11, 15, 25, 0.92) 0%, rgba(11, 15, 25, 0.98) 100%),
                    url('{bg_url}');
                background-size: cover;
                background-position: center;
                background-attachment: fixed;
            }}

            h1, h2, h3, .hero-heading, .movie-hero-title {{
                font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
            }}

            /* Top Streamlit Header */
            header[data-testid="stHeader"] {{
                background: rgba(11, 15, 25, 0.88) !important;
                border-bottom: 1px solid var(--border-subtle) !important;
                backdrop-filter: blur(8px);
            }}
            header[data-testid="stHeader"] svg,
            header[data-testid="stHeader"] button,
            header[data-testid="stHeader"] span {{
                color: var(--text-primary) !important;
                fill: var(--text-primary) !important;
            }}

            /* Main Content Typography */
            section[data-testid="stMain"] h1,
            section[data-testid="stMain"] h2,
            section[data-testid="stMain"] h3,
            section[data-testid="stMain"] p,
            section[data-testid="stMain"] span,
            section[data-testid="stMain"] label,
            section[data-testid="stMain"] div[data-testid="stCaptionContainer"],
            section[data-testid="stMain"] div[data-testid="stCaptionContainer"] * {{
                color: var(--text-primary) !important;
            }}

            /* Sidebar Design */
            section[data-testid="stSidebar"] {{
                background-color: var(--bg-secondary) !important;
                border-right: 1px solid var(--border-subtle) !important;
                transition: transform 0.25s cubic-bezier(0.4, 0, 0.2, 1);
            }}
            section[data-testid="stSidebar"] h1,
            section[data-testid="stSidebar"] h2,
            section[data-testid="stSidebar"] h3,
            section[data-testid="stSidebar"] p,
            section[data-testid="stSidebar"] span,
            section[data-testid="stSidebar"] label,
            section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {{
                color: var(--text-primary) !important;
            }}
            section[data-testid="stSidebar"] div[data-testid="stTickBarMin"],
            section[data-testid="stSidebar"] div[data-testid="stTickBarMax"] {{
                color: var(--text-secondary) !important;
                font-size: 0.78rem !important;
            }}

            .sidebar-brand {{
                display: flex;
                align-items: center;
                gap: 10px;
                padding: 4px 0 14px 0;
                border-bottom: 1px solid var(--border-subtle);
                margin-bottom: 14px;
            }}
            .sidebar-logo {{
                width: 36px;
                height: 36px;
                border-radius: 10px;
                background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%);
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 1.2rem;
                color: #0B0F19 !important;
                font-weight: 800;
                box-shadow: 0 4px 12px rgba(245, 158, 11, 0.3);
            }}
            .sidebar-title {{
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.25rem;
                font-weight: 800;
                color: var(--text-primary) !important;
                margin: 0;
                line-height: 1.1;
            }}
            .sidebar-tagline {{
                font-size: 0.74rem;
                color: var(--text-secondary) !important;
                margin: 0;
            }}
            .sidebar-section-label {{
                font-size: 0.74rem;
                font-weight: 700;
                letter-spacing: 0.08em;
                text-transform: uppercase;
                color: var(--text-secondary) !important;
                margin: 14px 0 8px 0;
            }}

            /* Engine Status Cards */
            .engine-status-row {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                background: var(--bg-card);
                border: 1px solid var(--border-subtle);
                border-radius: 10px;
                padding: 10px 12px;
                margin-bottom: 8px;
                font-size: 0.85rem;
            }}
            .engine-name {{
                color: var(--text-primary) !important;
                font-weight: 600;
            }}
            .status-dot-online {{
                color: var(--success) !important;
                font-weight: 700;
                font-size: 0.8rem;
            }}
            .status-dot-offline {{
                color: #EF4444 !important;
                font-weight: 700;
                font-size: 0.8rem;
            }}

            /* Search / Selectbox */
            div[data-baseweb="select"] > div {{
                background-color: var(--bg-secondary) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: 10px !important;
                min-height: 46px;
            }}
            div[data-baseweb="select"] *,
            div[data-baseweb="input"] input {{
                color: var(--text-primary) !important;
            }}
            ul[role="listbox"],
            div[role="listbox"],
            div[role="option"] {{
                background-color: var(--bg-secondary) !important;
                color: var(--text-primary) !important;
            }}
            div[role="option"]:hover {{
                background-color: var(--bg-card) !important;
            }}

            /* Primary CTA Button */
            div.stButton > button[kind="primary"] {{
                background: linear-gradient(135deg, #F59E0B 0%, #D97706 100%) !important;
                color: #0B0F19 !important;
                border: none !important;
                font-weight: 700 !important;
                border-radius: 10px !important;
                min-height: 46px !important;
                padding: 0 24px !important;
                transition: transform 0.18s ease, box-shadow 0.18s ease !important;
                box-shadow: 0 4px 14px rgba(245, 158, 11, 0.25) !important;
            }}
            div.stButton > button[kind="primary"]:hover {{
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(245, 158, 11, 0.4) !important;
            }}
            div.stButton > button[kind="primary"] p,
            div.stButton > button[kind="primary"] span {{
                color: #0B0F19 !important;
                font-weight: 700 !important;
            }}

            /* Secondary / Card Action Button */
            div.stButton > button[kind="secondary"] {{
                background-color: rgba(245, 158, 11, 0.12) !important;
                border: 1px solid rgba(245, 158, 11, 0.35) !important;
                color: var(--accent) !important;
                border-radius: 8px !important;
                font-size: 0.82rem !important;
                font-weight: 600 !important;
                padding: 6px 10px !important;
                transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.18s ease !important;
            }}
            div.stButton > button[kind="secondary"]:hover {{
                background-color: var(--accent) !important;
                border-color: var(--accent) !important;
                transform: translateY(-1px);
            }}
            div.stButton > button[kind="secondary"] p,
            div.stButton > button[kind="secondary"] span {{
                color: var(--accent) !important;
            }}
            div.stButton > button[kind="secondary"]:hover p,
            div.stButton > button[kind="secondary"]:hover span {{
                color: #0B0F19 !important;
            }}

            /* Hero Search Header */
            .hero-search-wrapper {{
                background: linear-gradient(135deg, #121A29 0%, #1E293B 100%);
                border: 1px solid var(--border-subtle);
                border-radius: 16px;
                padding: 28px 32px;
                margin-bottom: 18px;
                box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
            }}
            .hero-eyebrow {{
                display: inline-block;
                color: var(--accent) !important;
                font-size: 0.76rem;
                font-weight: 700;
                letter-spacing: 0.1em;
                text-transform: uppercase;
                margin-bottom: 8px;
            }}
            .hero-heading {{
                font-size: clamp(1.75rem, 3vw, 2.5rem);
                font-weight: 800;
                color: var(--text-primary) !important;
                margin: 0 0 8px 0;
                line-height: 1.15;
            }}
            .hero-desc {{
                font-size: 0.98rem;
                color: var(--text-secondary) !important;
                margin: 0;
                max-width: 680px;
                line-height: 1.5;
            }}

            /* Badges */
            .rating-badge {{
                display: inline-flex;
                align-items: center;
                gap: 6px;
                background: rgba(245, 158, 11, 0.14);
                border: 1px solid rgba(245, 158, 11, 0.4);
                color: #FBBF24 !important;
                padding: 5px 12px;
                border-radius: 8px;
                font-size: 0.9rem;
                font-weight: 700;
            }}
            .meta-chip {{
                display: inline-flex;
                align-items: center;
                gap: 5px;
                background: var(--bg-card);
                border: 1px solid var(--border-subtle);
                color: var(--text-secondary) !important;
                padding: 5px 12px;
                border-radius: 8px;
                font-size: 0.85rem;
                font-weight: 600;
            }}
            .genre-badge {{
                display: inline-block;
                background: rgba(148, 163, 184, 0.12);
                border: 1px solid rgba(148, 163, 184, 0.25);
                color: var(--text-primary) !important;
                padding: 4px 12px;
                border-radius: 999px;
                font-size: 0.8rem;
                font-weight: 500;
                margin: 4px 6px 4px 0;
            }}
            .match-badge {{
                display: inline-block;
                background: rgba(34, 197, 94, 0.14);
                border: 1px solid rgba(34, 197, 94, 0.35);
                color: var(--success) !important;
                padding: 3px 9px;
                border-radius: 6px;
                font-size: 0.76rem;
                font-weight: 700;
            }}

            /* Selected Movie Spotlight */
            .movie-hero-poster img {{
                width: 100% !important;
                aspect-ratio: 2 / 3 !important;
                object-fit: cover !important;
                border-radius: 14px !important;
                border: 1px solid var(--border-subtle) !important;
                box-shadow: 0 14px 34px rgba(0, 0, 0, 0.6) !important;
                transition: transform 0.3s ease !important;
            }}
            .movie-hero-poster img:hover {{
                transform: scale(1.02);
            }}
            .movie-hero-title {{
                font-size: clamp(1.6rem, 2.5vw, 2.2rem);
                font-weight: 800;
                color: var(--text-primary) !important;
                margin: 0 0 12px 0;
                line-height: 1.2;
            }}
            .movie-hero-meta-row {{
                display: flex;
                flex-wrap: wrap;
                gap: 8px;
                margin-bottom: 14px;
            }}
            .movie-hero-overview {{
                background: var(--bg-secondary);
                border: 1px solid var(--border-subtle);
                border-left: 3px solid var(--accent);
                border-radius: 0 10px 10px 0;
                padding: 14px 16px;
                color: #E2E8F0 !important;
                font-size: 0.95rem;
                line-height: 1.6;
                margin-top: 14px;
            }}
            .movie-hero-link {{
                display: inline-block;
                margin-top: 12px;
                color: var(--accent) !important;
                font-size: 0.86rem;
                font-weight: 600;
                text-decoration: none;
            }}
            .movie-hero-link:hover {{
                text-decoration: underline;
            }}

            /* Recommendation Cards */
            div[data-testid="stVerticalBlockBorderWrapper"] {{
                background-color: var(--bg-card) !important;
                border: 1px solid var(--border-subtle) !important;
                border-radius: 14px !important;
                padding: 10px !important;
                box-shadow: 0 6px 18px rgba(0, 0, 0, 0.38) !important;
                transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
                overflow: hidden;
            }}
            div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
                transform: translateY(-4px);
                border-color: rgba(245, 158, 11, 0.55) !important;
                box-shadow: 0 12px 26px rgba(0, 0, 0, 0.55) !important;
            }}
            div[data-testid="stVerticalBlockBorderWrapper"] img {{
                width: 100% !important;
                aspect-ratio: 2 / 3 !important;
                object-fit: cover !important;
                border-radius: 10px !important;
                transition: transform 0.3s ease !important;
            }}
            div[data-testid="stVerticalBlockBorderWrapper"]:hover img {{
                transform: scale(1.03);
            }}
            .card-title {{
                height: 40px;
                overflow: hidden;
                text-overflow: ellipsis;
                display: -webkit-box;
                -webkit-line-clamp: 2;
                -webkit-box-orient: vertical;
                font-weight: 700;
                font-size: 0.92rem;
                line-height: 1.3;
                color: var(--text-primary) !important;
                margin: 8px 0 4px 0;
            }}
            .card-meta {{
                display: flex;
                justify-content: space-between;
                align-items: center;
                font-size: 0.82rem;
                margin-bottom: 6px;
            }}
            .card-rating {{
                color: var(--text-primary) !important;
                font-weight: 600;
            }}
            .card-year {{
                color: var(--text-secondary) !important;
                font-weight: 500;
            }}
            .card-genre {{
                color: var(--text-secondary) !important;
                font-size: 0.76rem;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                margin-bottom: 8px;
            }}

            /* Section Header */
            .section-header {{
                display: flex;
                align-items: baseline;
                justify-content: space-between;
                border-bottom: 1px solid var(--border-subtle);
                padding-bottom: 8px;
                margin: 22px 0 16px 0;
            }}
            .section-title {{
                font-family: 'Plus Jakarta Sans', sans-serif;
                font-size: 1.35rem;
                font-weight: 700;
                color: var(--text-primary) !important;
                margin: 0;
            }}
            .section-count {{
                font-size: 0.85rem;
                color: var(--text-secondary) !important;
            }}

            /* Responsive Tweaks */
            @media (max-width: 768px) {{
                .hero-search-wrapper {{
                    padding: 20px 18px;
                }}
                .movie-hero-title {{
                    margin-top: 12px;
                }}
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# REUSABLE UI COMPONENTS
# ============================================================
def render_rating_badge(rating) -> str:
    """Return HTML for a cinematic rating badge."""
    if rating is None or (isinstance(rating, float) and np.isnan(rating)):
        display = "N/A"
    elif isinstance(rating, (int, float, np.floating, np.integer)):
        display = f"{float(rating):.1f} / 10"
    else:
        display = html.escape(str(rating))
    return f"<span class='rating-badge'>⭐ {display}</span>"


def render_genre_badges(genres, limit: int = 6) -> str:
    """Return HTML for a row of genre badges."""
    if not genres:
        return ""
    chips = "".join(
        f"<span class='genre-badge'>{html.escape(str(g))}</span>" for g in genres[:limit]
    )
    return f"<div>{chips}</div>"


def render_engine_status(ok_p1: bool, ok_p2: bool, ok_faiss: bool):
    """Render engine status indicators inside the sidebar."""
    st.markdown("<div class='sidebar-section-label'>Engine Status</div>", unsafe_allow_html=True)
    p1_html = (
        "<span class='status-dot-online'>● Online</span>"
        if ok_p1
        else "<span class='status-dot-offline'>● Offline</span>"
    )
    p2_html = (
        "<span class='status-dot-online'>● Online</span>"
        if ok_p2 and ok_faiss
        else (
            "<span class='status-dot-online'>● TF-IDF</span>"
            if ok_p2
            else "<span class='status-dot-offline'>● Offline</span>"
        )
    )
    st.markdown(
        f"""
        <div class='engine-status-row'>
            <span class='engine-name'>Phase 1 · Cosine</span>{p1_html}
        </div>
        <div class='engine-status-row'>
            <span class='engine-name'>Phase 2 · FAISS</span>{p2_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar(ok_p1: bool, ok_p2: bool, ok_faiss: bool):
    """Render the CineMatch navigation and recommendation settings sidebar."""
    with st.sidebar:
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">C</div>
                <div>
                    <p class="sidebar-title">CineMatch</p>
                    <p class="sidebar-tagline">Neural Movie Discovery</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<div class='sidebar-section-label'>Recommendation Settings</div>", unsafe_allow_html=True)
        n_recs = st.slider("Recommendations Count", 5, 20, 10)
        year_range = st.slider("Year Range", 1960, 2024, (1960, 2024))
        min_votes = st.slider("Minimum Votes Threshold", 0, 5000, 500, step=50)

        st.markdown("<hr style='border-color: rgba(148,163,184,0.16); margin: 16px 0;'>", unsafe_allow_html=True)
        render_engine_status(ok_p1, ok_p2, ok_faiss)

    return n_recs, year_range, min_votes


def render_search_bar(all_titles: list):
    """Render the hero banner and movie search bar, preserving selection state."""
    st.markdown(
        """
        <div class="hero-search-wrapper">
            <span class="hero-eyebrow">CineMatch Discovery Engine</span>
            <h1 class="hero-heading">Discover Your Next Favourite Movie</h1>
            <p class="hero-desc">
                Search across thousands of films powered by TF-IDF semantic embeddings,
                FAISS vector similarity, and weighted audience ratings.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    current_active = st.session_state.get("active_search", None)
    options = [""] + all_titles
    default_idx = options.index(current_active) if current_active in options else 0

    col_input, col_btn = st.columns([5, 1], gap="small")
    with col_input:
        selected = st.selectbox(
            "Search for a movie",
            options,
            index=default_idx,
            label_visibility="collapsed",
            placeholder="Type or select a movie title (e.g., Inception, The Dark Knight)...",
        )
    with col_btn:
        search_clicked = st.button("Search", type="primary", width="stretch")

    if search_clicked and selected:
        st.session_state["active_search"] = selected
    elif selected == "" and not search_clicked:
        st.session_state["active_search"] = None

    # Quick-pick discovery chips when idle
    if not st.session_state.get("active_search"):
        featured = [t for t in ["Inception", "The Dark Knight", "Interstellar", "Parasite", "Spirited Away"] if t in all_titles]
        if featured:
            st.caption("Popular starting points:")
            chip_cols = st.columns(len(featured), gap="small")
            for idx, title in enumerate(featured):
                with chip_cols[idx]:
                    if st.button(f"🎬 {title}", key=f"quick_{idx}", width="stretch"):
                        st.session_state["active_search"] = title
                        st.rerun()


def render_loading_state(message: str = "Scanning Neural Database..."):
    """Return a Streamlit spinner context for loading states."""
    return st.spinner(message)


def render_movie_hero(src: pd.Series):
    """Render the cinematic two-column Selected Movie spotlight."""
    st.markdown(
        "<div class='section-header'><h2 class='section-title'>Selected Movie</h2></div>",
        unsafe_allow_html=True,
    )

    sc1, sc2 = st.columns([2.2, 4.8], gap="large")

    with sc1:
        source_poster = PLACEHOLDER
        if "poster_path" in src and pd.notna(src["poster_path"]):
            source_poster = poster_p2(src["poster_path"])
        elif "title" in src:
            yr = str(int(src["release_year"])) if "release_year" in src and pd.notna(src["release_year"]) else ""
            source_poster = poster_p1(src["title"], yr)

        st.markdown("<div class='movie-hero-poster'>", unsafe_allow_html=True)
        st.image(source_poster, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

    with sc2:
        title_safe = html.escape(str(src.get("title", "Unknown Title")))
        st.markdown(f"<h2 class='movie-hero-title'>{title_safe}</h2>", unsafe_allow_html=True)

        rating = src.get("weighted_rating", src.get("vote_average", None))
        meta_parts = [render_rating_badge(rating)]

        if "release_date" in src and pd.notna(src["release_date"]):
            meta_parts.append(f"<span class='meta-chip'>📅 {html.escape(str(src['release_date'])[:4])}</span>")
        elif "release_year" in src and pd.notna(src["release_year"]):
            meta_parts.append(f"<span class='meta-chip'>📅 {int(src['release_year'])}</span>")

        if "vote_count" in src and pd.notna(src["vote_count"]):
            meta_parts.append(f"<span class='meta-chip'>🗳️ {int(src['vote_count']):,} votes</span>")

        if "original_language" in src and pd.notna(src["original_language"]):
            meta_parts.append(f"<span class='meta-chip'>🌐 {html.escape(str(src['original_language']).upper())}</span>")

        st.markdown(f"<div class='movie-hero-meta-row'>{''.join(meta_parts)}</div>", unsafe_allow_html=True)

        genres = src.get("genres_list", src.get("genres", []))
        if genres:
            st.markdown(render_genre_badges(genres, limit=6), unsafe_allow_html=True)

        overview = src.get("overview", "")
        if pd.notna(overview) and str(overview).strip():
            st.markdown(
                f"<div class='movie-hero-overview'>{html.escape(str(overview))}</div>",
                unsafe_allow_html=True,
            )

        imdb_id = src.get("imdb_id", None)
        if pd.notna(imdb_id) and str(imdb_id).strip().startswith("tt"):
            st.markdown(
                f"<a class='movie-hero-link' href='https://www.imdb.com/title/{html.escape(str(imdb_id).strip())}/' target='_blank'>View on IMDb ↗</a>",
                unsafe_allow_html=True,
            )


def render_movie_card(mv: pd.Series, card_idx: int):
    """Render an individual interactive recommendation card."""
    title_str = str(mv.get("title", "Untitled"))
    title_safe = html.escape(title_str)

    rating_val = None
    if "weighted_rating" in mv and pd.notna(mv["weighted_rating"]):
        rating_val = f"⭐ {float(mv['weighted_rating']):.1f}"
    elif "vote_average" in mv and pd.notna(mv["vote_average"]):
        rating_val = f"⭐ {float(mv['vote_average']):.1f}"
    else:
        rating_val = "⭐ N/A"

    year_val = ""
    if "year" in mv and pd.notna(mv["year"]):
        year_val = str(int(mv["year"]))
    elif "release_year" in mv and pd.notna(mv["release_year"]):
        year_val = str(int(mv["release_year"]))

    genres = mv.get("genres_list", mv.get("genres", []))
    genre_str = ", ".join(str(g) for g in genres[:2]) if isinstance(genres, list) and genres else ""

    with st.container(border=True):
        st.image(mv.get("poster", PLACEHOLDER), width="stretch")
        st.markdown(f"<div class='card-title' title='{title_safe}'>{title_safe}</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='card-meta'><span class='card-rating'>{rating_val}</span><span class='card-year'>{year_val}</span></div>",
            unsafe_allow_html=True,
        )
        if genre_str:
            st.markdown(f"<div class='card-genre'>{html.escape(genre_str)}</div>", unsafe_allow_html=True)

        if "similarity" in mv:
            score = mv.get("final_score", mv["similarity"])
            st.markdown(f"<span class='match-badge'>🎯 {float(score):.0%} Match</span>", unsafe_allow_html=True)

        if st.button("Explore Similar", key=f"card_btn_{card_idx}_{title_str}", width="stretch"):
            st.session_state["active_search"] = title_str
            st.rerun()


def render_movie_carousel(res: pd.DataFrame):
    """Render the responsive recommendation gallery grid."""
    st.markdown(
        f"""
        <div class='section-header'>
            <h2 class='section-title'>Recommended For You</h2>
            <span class='section-count'>{len(res)} matches</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cols = st.columns(5, gap="medium")
    for i, (_, mv) in enumerate(res.iterrows()):
        with cols[i % 5]:
            render_movie_card(mv, i)


# ============================================================
# MAIN APPLICATION FLOW
# ============================================================
inject_design_system()

with render_loading_state("Initializing CineMatch Database..."):
    df1, sim1, ok1 = load_p1()
    df2, ok2 = load_p2()
    fi, fn, ok_faiss = load_faiss()

title_map = {}
if ok1:
    for t in df1["title"]:
        if str(t).strip():
            title_map[str(t).strip().lower()] = str(t).strip()
if ok2:
    for t in df2["title"]:
        if str(t).strip():
            title_map[str(t).strip().lower()] = str(t).strip()

all_titles = sorted(title_map.values(), key=lambda x: x.lower())

n_recs, year_range, min_votes = render_sidebar(ok1, ok2, ok_faiss)
render_search_bar(all_titles)

active_target = st.session_state.get("active_search", None)

if active_target:
    with render_loading_state(f"Finding movies similar to '{active_target}'..."):
        res, src = pd.DataFrame(), None

        if ok2:
            res, src = rec_p2(active_target, n_recs, min_votes, year_range, df2, fi, fn)

        if (src is None or res.empty) and ok1 and sim1 is not None:
            res, src = rec_p1(active_target, n_recs, year_range, df1, sim1)

        if src is None:
            st.error(f"⚠ '{active_target}' was not found in the database.")
        elif res.empty:
            st.warning(f"⚠ '{active_target}' was found, but no recommendations matched your current filters.")
        else:
            if st.session_state.get("last_toasted") != active_target:
                st.toast(f"Loaded {len(res)} recommendations for {active_target}", icon="🎬")
                st.session_state["last_toasted"] = active_target

            render_movie_hero(src)
            render_movie_carousel(res)
