import streamlit as st
import pandas as pd
import numpy as np
import pickle
import ast
import requests
import os
import re
import base64

st.set_page_config(
    page_title="CineMatch — Fast Movie Recommender",
    layout="wide",
    initial_sidebar_state="expanded"
)

LOCAL_BG_PATH = "background_image.png"

def get_base64_image(image_path):
    if os.path.exists(image_path):
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode('utf-8')
    return None

bg_b64 = get_base64_image(LOCAL_BG_PATH)

if bg_b64:
    ext = LOCAL_BG_PATH.split('.')[-1].lower()
    mime = "image/jpeg" if ext in ['jpg', 'jpeg'] else "image/png"
    bg_url = f"data:{mime};base64,{bg_b64}"
else:
    bg_url = "https://images.unsplash.com/photo-1489599849927-2ee91cede3ba?auto=format&fit=crop&w=1920&q=80"

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;600;700;800&display=swap');

    /* 1. Cinematic Dark Background */
    .stApp {{
        background: radial-gradient(circle at top right, rgba(229, 9, 20, 0.14), transparent 45%),
                    radial-gradient(circle at bottom left, rgba(245, 158, 11, 0.10), transparent 45%),
                    linear-gradient(rgba(10, 14, 22, 0.88), rgba(10, 14, 22, 0.96)),
                    url('{bg_url}');
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
        font-family: 'Outfit', sans-serif;
    }}

    /* Sidebar Glassmorphism & Crisp White Text */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, rgba(15, 20, 32, 0.96) 0%, rgba(10, 13, 20, 0.99) 100%) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.14) !important;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] div[data-testid="stTickBarMin"],
    section[data-testid="stSidebar"] div[data-testid="stTickBarMax"] {{
        color: #FFFFFF !important;
    }}

    /* 2. Text Formatting */
    section[data-testid="stMain"] h1,
    section[data-testid="stMain"] h2,
    section[data-testid="stMain"] h3,
    section[data-testid="stMain"] p,
    section[data-testid="stMain"] span,
    section[data-testid="stMain"] label,
    section[data-testid="stMain"] small,
    section[data-testid="stMain"] div[data-testid="stCaptionContainer"],
    section[data-testid="stMain"] div[data-testid="stCaptionContainer"] * {{
        color: #FFFFFF !important;
    }}

    .movie-card-rating {{
        color: #FFFFFF !important;
        font-size: 0.88rem;
        font-weight: 600;
        margin-bottom: 4px;
    }}

    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[role="option"] {{
        color: #0F172A !important;
    }}

    /* Hero Banner */
    .hero-banner {{
        background: linear-gradient(135deg, rgba(229, 9, 20, 0.18) 0%, rgba(245, 158, 11, 0.12) 50%, rgba(22, 27, 34, 0.85) 100%);
        border: 1px solid rgba(255, 255, 255, 0.15);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 20px;
        backdrop-filter: blur(12px);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
    }}
    .hero-title {{
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #FFFFFF 0%, #FFB703 55%, #FF4B4B 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.15;
    }}
    .hero-subtitle {{
        color: #CBD5E1 !important;
        font-size: 1rem;
        margin-top: 6px;
        margin-bottom: 0;
    }}

    /* Primary Button Gradient */
    div.stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, #E50914 0%, #F59E0B 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        padding: 0.55rem 1.6rem !important;
        border-radius: 10px !important;
        box-shadow: 0 4px 15px rgba(229, 9, 20, 0.4) !important;
        transition: transform 0.15s ease, box-shadow 0.15s ease !important;
    }}
    div.stButton > button[kind="primary"]:hover {{
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(245, 158, 11, 0.5) !important;
    }}

    /* Genre & Status Pills */
    .genre-pill {{
        display: inline-block;
        background: rgba(255, 183, 3, 0.15);
        border: 1px solid rgba(255, 183, 3, 0.45);
        color: #FFD166 !important;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 3px 6px 3px 0;
    }}
    .rating-badge {{
        display: inline-block;
        background: linear-gradient(90deg, rgba(229, 9, 20, 0.25), rgba(245, 158, 11, 0.25));
        border: 1px solid rgba(255, 183, 3, 0.5);
        color: #FFFFFF !important;
        padding: 5px 14px;
        border-radius: 10px;
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 10px;
    }}
    .match-badge {{
        display: inline-block;
        background: rgba(16, 185, 129, 0.18);
        border: 1px solid rgba(16, 185, 129, 0.45);
        color: #6EE7B7 !important;
        padding: 2px 8px;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-top: 4px;
    }}
    .status-pill {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-radius: 10px;
        padding: 8px 12px;
        margin-bottom: 8px;
        font-size: 0.88rem;
        color: #FFFFFF !important;
    }}

    /* 3. Individual Recommendation Card Styling */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: linear-gradient(180deg, rgba(24, 31, 46, 0.88) 0%, rgba(15, 20, 30, 0.94) 100%) !important;
        border: 1px solid rgba(255, 255, 255, 0.16) !important;
        border-radius: 14px !important;
        padding: 10px !important;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.55) !important;
        backdrop-filter: blur(10px) !important;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
    }}

    div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
        transform: translateY(-5px);
        border-color: rgba(255, 183, 3, 0.65) !important;
        box-shadow: 0 12px 28px rgba(229, 9, 20, 0.22) !important;
    }}

    /* Individual Card Poster Standard 2:3 Ratio */
    div[data-testid="stVerticalBlockBorderWrapper"] img {{
        width: 100% !important;
        aspect-ratio: 2 / 3 !important;
        object-fit: cover !important;
        border-radius: 10px !important;
    }}

    /* Fixed height title box for uniform alignment */
    .movie-card-title {{
        height: 40px;
        overflow: hidden;
        text-overflow: ellipsis;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        font-weight: 700;
        margin-top: 8px;
        margin-bottom: 4px;
        font-size: 0.94rem;
        line-height: 1.2;
        color: #F8FAFC !important;
    }}

    /* 4. Searched Movie Section Styling */
    .searched-poster-container img {{
        border-radius: 14px !important;
        box-shadow: 0 12px 28px rgba(0, 0, 0, 0.75) !important;
        border: 1px solid rgba(255, 183, 3, 0.35) !important;
    }}
    .overview-box {{
        background: rgba(255, 255, 255, 0.04);
        border-left: 3px solid #F59E0B;
        padding: 12px 16px;
        border-radius: 0 10px 10px 0;
        color: #E2E8F0 !important;
        font-size: 0.95rem;
        line-height: 1.55;
        margin-top: 12px;
    }}
</style>
""", unsafe_allow_html=True)

GDRIVE_FILES = {
    "phase1_csv": "156oCPFhOYvGYb8uFiZ66iipS6leJGlY1",
    "phase2_csv": "1ymrSogLEUqSa16NH4fhMrt-bcDCXb1XQ",
    "faiss_index": "1uHdkFkK6x77XhpnF0nlldC-AFYBx-IzX",
    "tfidf_npy": "1e2QAOXKhQ09U9E2HJgejcKLqv-sFH1So"
}

P1_LOCAL_PATH = "data/phase1.csv"
P2_LOCAL_PATH = "data/phase2.csv"
FAISS_LOCAL_PATH = "data/faiss_index.bin"
NPY_LOCAL_PATH = "data/tfidf_normalized.npy"

def extract_gdrive_id(link_or_id):
    if not link_or_id or "PASTE_YOUR_" in link_or_id:
        return None
    match = re.search(r'/d/([a-zA-Z0-9_-]+)', link_or_id)
    if match:
        return match.group(1)
    match_param = re.search(r'id=([a-zA-Z0-9_-]+)', link_or_id)
    if match_param:
        return match_param.group(1)
    return link_or_id.strip()

def ensure_file_exists(local_path, gdrive_key, alternative_paths=[]):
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

try:
    OMDB_API_KEY = st.secrets["OMDB_KEY"]
except:
    OMDB_API_KEY = "11880d33"

TMDB_IMG = "https://image.tmdb.org/t/p/w500"
PLACEHOLDER = "https://placehold.co/500x750/06060f/1a1a2e?text=No+Poster"

@st.cache_data(show_spinner=False)
def load_p1():
    try:
        p1_path = ensure_file_exists(
            P1_LOCAL_PATH, 
            "phase1_csv", 
            ["phase1/tmdb_preprocessed.csv", "phase1/tmdb_features.csv", "phase1.csv"]
        )
        if not p1_path:
            return None, None, False

        df = pd.read_csv(p1_path)

        df['title'] = df['title'].fillna("") if 'title' in df.columns else ""
        if 'tags' in df.columns:
            df['tags'] = df['tags'].fillna("")
        elif 'overview' in df.columns:
            df['tags'] = df['overview'].fillna("")
        else:
            df['tags'] = ""

        if 'release_year' not in df.columns and 'release_date' in df.columns:
            df['release_year'] = pd.to_datetime(df['release_date'], errors='coerce').dt.year
        if 'weighted_rating' not in df.columns and 'vote_average' in df.columns:
            df['weighted_rating'] = df['vote_average']
        if 'movie_id' not in df.columns and 'id' in df.columns:
            df['movie_id'] = df['id']

        def parse_list(x):
            try: return ast.literal_eval(str(x))
            except: return []

        if 'genres' in df.columns:
            df['genres'] = df['genres'].apply(parse_list)
        else:
            df['genres'] = [[] for _ in range(len(df))]

        sim = None
        for pkl_path in ['data/cosine_sim.pkl', 'cosine_sim.pkl', 'phase1/movie_df.pkl']:
            if os.path.exists(pkl_path):
                try:
                    with open(pkl_path, 'rb') as f:
                        sim = pickle.load(f)
                    if isinstance(sim, pd.DataFrame):
                        sim = None
                    else:
                        break
                except:
                    sim = None

        if sim is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
            matrix = tfidf.fit_transform(df['tags'])
            sim = cosine_similarity(matrix, matrix)
            os.makedirs('data', exist_ok=True)
            with open('data/cosine_sim.pkl', 'wb') as f:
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
            ["phase2/data/tmdb_phase2_features.csv", "phase2.csv"]
        )
        if not p2_path:
            return None, False

        df = pd.read_csv(p2_path)
        df['title'] = df['title'].fillna("")
        if 'tags' in df.columns:
            df['tags'] = df['tags'].fillna("")
        elif 'overview' in df.columns:
            df['tags'] = df['overview'].fillna("")

        def parse_list(x):
            try: return ast.literal_eval(str(x))
            except: return []

        if 'genres_list' in df.columns:
            df['genres_list'] = df['genres_list'].apply(parse_list)
        elif 'genres' in df.columns:
            df['genres_list'] = df['genres'].apply(parse_list)
        else:
            df['genres_list'] = [[] for _ in range(len(df))]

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
            ["phase2/data/faiss_index.bin", "faiss_index.bin"]
        )
        npy_path = ensure_file_exists(
            NPY_LOCAL_PATH, 
            "tfidf_npy", 
            ["phase2/data/tfidf_normalized.npy", "tfidf_normalized.npy"]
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
    if path and str(path) not in ['nan', '', 'None']:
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
            p = r.json().get('Poster', '')
            if p and p != 'N/A':
                return p
    except:
        pass
    return PLACEHOLDER

def rec_p1(title, n, year_range, df, sim):
    m = df[df['title'].astype(str).str.strip().str.lower() == title.strip().lower()]
    if m.empty: return pd.DataFrame(), None
    idx = m.index[0]

    scores = sorted(list(enumerate(sim[idx])), key=lambda x: x[1], reverse=True)[1:n*5+1]
    inds = [i[0] for i in scores]
    res = df.iloc[inds].copy()
    res['similarity'] = [round(s[1], 3) for s in scores]

    if 'release_year' in res.columns:
        res = res[(res['release_year'] >= year_range[0]) & (res['release_year'] <= year_range[1])]
    res = res.head(n)

    res['poster'] = res.apply(
        lambda r: poster_p1(r['title'], str(int(r['release_year'])) if 'release_year' in r and pd.notna(r['release_year']) else ""), axis=1)
    return res, df.iloc[idx]

def rec_p2(title, n, min_votes, year_range, df, idx_faiss, norm):
    m = df[df['title'].astype(str).str.strip().str.lower() == title.strip().lower()]
    if m.empty: return pd.DataFrame(), None
    midx = m.index[0]

    if idx_faiss is not None and norm is not None:
        qv = norm[midx:midx+1].astype('float32')
        dists, inds = idx_faiss.search(qv, min(200, idx_faiss.ntotal))
        valid_inds = [i for i in inds[0] if i != midx and i >= 0]
        valid_dists = [raw_d for raw_i, raw_d in zip(inds[0], dists[0]) if raw_i != midx and raw_i >= 0]

        res = df.iloc[valid_inds].copy()
        res['similarity'] = [round(float(d), 3) for d in valid_dists[:len(res)]]
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity as cos_sim
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        matrix = tfidf.fit_transform(df['tags'])
        qv = matrix[midx]
        sims = cos_sim(qv, matrix).flatten()
        sims[midx] = 0
        top_inds = sims.argsort()[::-1][:200]

        res = df.iloc[top_inds].copy()
        res['similarity'] = [round(float(sims[i]), 3) for i in top_inds]

    if 'release_date' in res.columns:
        res['year'] = pd.to_datetime(res['release_date'], errors='coerce').dt.year
    elif 'release_year' in res.columns:
        res['year'] = res['release_year']
    else:
        res['year'] = 2000

    if 'vote_count' in res.columns:
        filtered_res = res[(res['vote_count'] >= min_votes) & (res['year'] >= year_range[0]) & (res['year'] <= year_range[1])]
        if len(filtered_res) == 0:
            filtered_res = res[(res['year'] >= year_range[0]) & (res['year'] <= year_range[1])]
        res = filtered_res
    else:
        res = res[(res['year'] >= year_range[0]) & (res['year'] <= year_range[1])]

    if len(res) > 0:
        mv = res['vote_count'].max() if 'vote_count' in res.columns and len(res) > 0 else 1
        vc = res['vote_count'] if 'vote_count' in res.columns else 1
        res['final_score'] = (res['similarity'] * 0.7 + vc / max(mv, 1) * 0.3)
        res = res.sort_values('final_score', ascending=False).head(n).reset_index(drop=True)
        res['poster'] = res['poster_path'].apply(poster_p2) if 'poster_path' in res.columns else PLACEHOLDER

    return res, df.iloc[midx]

with st.spinner("Initializing Database..."):
    df1, sim1, ok1 = load_p1()
    df2, ok2 = load_p2()
    fi, fn, ok_faiss = load_faiss()

title_map = {}
if ok1:
    for t in df1['title']:
        if str(t).strip(): title_map[str(t).strip().lower()] = str(t).strip()
if ok2:
    for t in df2['title']:
        if str(t).strip(): title_map[str(t).strip().lower()] = str(t).strip()

all_titles = sorted(title_map.values(), key=lambda x: x.lower())

# ============================================================
# UI BUILDER
# ============================================================
st.markdown("""
<div class="hero-banner">
    <h1 class="hero-title">🎬 CineMatch — Neural Movie Recommender</h1>
    <p class="hero-subtitle">Discover your next favorite film using TF-IDF embeddings, FAISS vector search &amp; weighted ratings.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("🎛️ Search Settings")
    n_recs = st.slider("Recommendations Count", 5, 20, 10)
    year_range = st.slider("Year Range", 1960, 2024, (1960, 2024))
    min_votes = st.slider("Quality Threshold (Min Votes)", 0, 5000, 500)

    st.write("---")
    st.write("### ⚡ Engine Status")
    p1_badge = "🟢 Online" if ok1 else "🔴 Offline"
    p2_badge = "🟢 Online" if ok2 and ok_faiss else "🔴 Offline"
    st.markdown(f"<div class='status-pill'><span>Phase 1 (Cosine)</span><span>{p1_badge}</span></div>", unsafe_allow_html=True)
    st.markdown(f"<div class='status-pill'><span>Phase 2 (FAISS)</span><span>{p2_badge}</span></div>", unsafe_allow_html=True)

selected = st.selectbox("Search for a movie:", [""] + all_titles)
btn = st.button("Search", type="primary")

if btn and selected:
    st.session_state['active_search'] = selected
elif selected == "":
    st.session_state['active_search'] = None

active_target = st.session_state.get('active_search', None)

if active_target:
    with st.spinner("Scanning Neural Database..."):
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
            st.success("Matches updated!")

            st.write("---")
            st.subheader("Selected Movie")
            
            # Increased poster column width ratio from [2, 5] to [2.5, 4.5] (20%+ larger poster)
            sc1, sc2 = st.columns([2.5, 4.5], gap="large")

            with sc1:
                source_poster = PLACEHOLDER
                if 'poster_path' in src and pd.notna(src['poster_path']):
                    source_poster = poster_p2(src['poster_path'])
                elif 'title' in src:
                    yr = str(int(src['release_year'])) if 'release_year' in src and pd.notna(src['release_year']) else ""
                    source_poster = poster_p1(src['title'], yr)
                
                st.markdown("<div class='searched-poster-container'>", unsafe_allow_html=True)
                st.image(source_poster, width="stretch")
                st.markdown("</div>", unsafe_allow_html=True)

            with sc2:
                st.write(f"## {src['title']}")
                rating = src.get('weighted_rating', src.get('vote_average', 'N/A'))
                year_val = ""
                if 'release_date' in src and pd.notna(src['release_date']):
                    year_val = f" &nbsp;|&nbsp; 📅 {str(src['release_date'])[:4]}"
                elif 'release_year' in src and pd.notna(src['release_year']):
                    year_val = f" &nbsp;|&nbsp; 📅 {int(src['release_year'])}"
                st.markdown(f"<div class='rating-badge'>⭐ {rating} / 10{year_val}</div>", unsafe_allow_html=True)

                genres = src.get('genres_list', src.get('genres', []))
                if genres:
                    pills_html = "".join([f"<span class='genre-pill'>{str(g)}</span>" for g in genres[:6]])
                    st.markdown(f"<div>{pills_html}</div>", unsafe_allow_html=True)

                overview = src.get('overview', '')
                if pd.notna(overview) and str(overview).strip():
                    st.markdown(f"<div class='overview-box'>{str(overview)}</div>", unsafe_allow_html=True)

            st.write("---")
            st.subheader(f"Recommended Movies ({len(res)})")

            # Grid Rendering using explicit container borders
            cols = st.columns(5, gap="medium")
            for i, (_, mv) in enumerate(res.iterrows()):
                with cols[i % 5]:
                    with st.container(border=True):
                        st.image(mv.get('poster', PLACEHOLDER), width="stretch")
                        st.markdown(f"<div class='movie-card-title'>{mv['title']}</div>", unsafe_allow_html=True)

                        rating_txt = ""
                        if 'weighted_rating' in mv and pd.notna(mv['weighted_rating']):
                            rating_txt = f"⭐ {float(mv['weighted_rating']):.1f}/10"
                        elif 'vote_average' in mv and pd.notna(mv['vote_average']):
                            rating_txt = f"⭐ {float(mv['vote_average']):.1f}/10"
                        if rating_txt:
                            st.markdown(f"<div class='movie-card-rating'>{rating_txt}</div>", unsafe_allow_html=True)

                        if 'similarity' in mv:
                            score = mv.get('final_score', mv['similarity'])
                            st.markdown(f"<span class='match-badge'>🎯 {float(score):.0%} Match</span>", unsafe_allow_html=True)