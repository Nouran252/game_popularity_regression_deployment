"""
pages/predict_page.py  ──  SteamML · Predict New Game
Updated to match regression.py pipeline:
  - Models: DecisionTree, RandomForest, BaggingRegressor
  - Target: RecommendationCount (raw counts, NO log transform)
  - Feature selection: dominant-value + VarianceThreshold + RF importance (>= 0.001)
  - Predictions are raw recommendation counts (no expm1 needed)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib, os, re, traceback, io, warnings
warnings.filterwarnings("ignore")

import nltk

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# sklearn — imported lazily to reduce startup memory
def _sklearn_metrics():
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    return mean_squared_error, mean_absolute_error, r2_score

def _sklearn_fs():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.feature_selection import VarianceThreshold
    return RandomForestRegressor, VarianceThreshold

# ─────────────────────────────────────────────────────────────────
# CONSTANTS — updated to match regression.py
# ─────────────────────────────────────────────────────────────────
MODELS_DIR = "./models"
TARGET     = "RecommendationCount"          # raw counts — no log transform

MODEL_FILES = {
    "Decision Tree"  : "decision_tree_tuned.pkl",
    "Random Forest"  : "random_forest_tuned.pkl",
    "Bagging"        : "bagging_tuned.pkl",
}
MODEL_COLORS = {
    "Decision Tree"  : "#8D6E63",
    "Random Forest"  : "#1D9E75",
    "Bagging"        : "#4C8EDA",
}
MODEL_DESC = {
    "Decision Tree": (
        "Single decision tree with randomised hyperparameter search. "
        "Interpretable and fast; higher variance without regularisation.",
        ["max_depth", "min_samples_leaf", "min_samples_split", "max_features", "criterion"]
    ),
    "Random Forest": (
        "Ensemble of decorrelated decision trees (bagging). "
        "Naturally captures non-linearities; robust to overfitting.",
        ["n_estimators", "max_depth", "min_samples_leaf", "min_samples_split", "max_features"]
    ),
    "Bagging": (
        "Bagging regressor with decision-tree base estimators. "
        "Reduces variance by averaging predictions over bootstrapped samples.",
        ["n_estimators", "max_samples", "max_features", "bootstrap", "bootstrap_features"]
    ),
}

# Feature-selection constants (mirrors regression.py)
DOMINANT_THRESHOLD = 0.95
VAR_THRESHOLD      = 0.001
IMP_THRESHOLD      = 0.001

# Columns that should NOT be IQR-capped (log-transformed instead)
NO_IQR_COLS = [
    "RequiredAge", "DemoCount", "DeveloperCount",
    "DLCCount", "PackageCount", "PublisherCount",
]

# Continuous columns that the scaler was fitted on (order matters!)
CONT_FEAT_COLS_FOR_SCALING = [
    "Metacritic", "MovieCount",
    "SteamSpyOwners", "SteamSpyOwnersVariance",
    "SteamSpyPlayersEstimate", "SteamSpyPlayersVariance",
    "AchievementCount", "AchievementHighlightedCount",
    "PriceInitial", "PriceFinal",
    "release_year", "release_month", "game_age_days",
    "num_languages", "about_length", "short_length", "detail_length",
    "SteamSpyOwners_log", "SteamSpyOwnersVariance_log",
    "SteamSpyPlayersEstimate_log", "SteamSpyPlayersVariance_log",
    "price_per_language", "metacritic_x_age",
    "owners_per_achievement", "dlc_x_owners", "movie_x_owners",
    "RequiredAge", "DemoCount", "DeveloperCount",
    "DLCCount", "PackageCount", "PublisherCount",
    "ScreenshotCount",
]

# NLP field map
NLP_FIELD_MAP = {
    "about"           : "AboutText",
    "short"           : "ShortDescrip",
    "detail"          : "DetailedDescrip",
    "reviews"         : "Reviews",
    "name"            : "ResponseName",
    "PCMinReqsText"   : "PCMinReqsText",
    "PCRecReqsText"   : "PCRecReqsText",
    "LinuxMinReqsText": "LinuxMinReqsText",
    "MacMinReqsText"  : "MacMinReqsText",
}

RAW_COLS = [
    "QueryID","ResponseID","QueryName","ResponseName","ReleaseDate",
    "RequiredAge","DemoCount","DeveloperCount","DLCCount","Metacritic",
    "MovieCount","PackageCount","RecommendationCount","PublisherCount",
    "ScreenshotCount","SteamSpyOwners","SteamSpyOwnersVariance",
    "SteamSpyPlayersEstimate","SteamSpyPlayersVariance",
    "AchievementCount","AchievementHighlightedCount",
    "ControllerSupport","IsFree","FreeVerAvail","PurchaseAvail",
    "SubscriptionAvail","PlatformWindows","PlatformLinux","PlatformMac",
    "PCReqsHaveMin","PCReqsHaveRec","LinuxReqsHaveMin","LinuxReqsHaveRec",
    "MacReqsHaveMin","MacReqsHaveRec","CategorySinglePlayer",
    "CategoryMultiplayer","CategoryCoop","CategoryMMO",
    "CategoryInAppPurchase","CategoryIncludeSrcSDK",
    "CategoryIncludeLevelEditor","CategoryVRSupport",
    "GenreIsNonGame","GenreIsIndie","GenreIsAction","GenreIsAdventure",
    "GenreIsCasual","GenreIsStrategy","GenreIsRPG","GenreIsSimulation",
    "GenreIsEarlyAccess","GenreIsFreeToPlay","GenreIsSports",
    "GenreIsRacing","GenreIsMassivelyMultiplayer",
    "PriceCurrency","PriceInitial","PriceFinal",
    "SupportEmail","SupportURL","AboutText","Background","ShortDescrip",
    "DetailedDescrip","DRMNotice","ExtUserAcctNotice","HeaderImage",
    "LegalNotice","Reviews","SupportedLanguages","Website",
    "PCMinReqsText","PCRecReqsText","LinuxMinReqsText","LinuxRecReqsText",
    "MacMinReqsText","MacRecReqsText",
]

FORM_NUMERIC = {
    "Metacritic"               : (0,   100,  0),
    "PriceInitial"             : (0.0, 200.0, 9.99),
    "PriceFinal"               : (0.0, 200.0, 9.99),
    "RequiredAge"              : (0,   18,    0),
    "DLCCount"                 : (0,   200,   0),
    "MovieCount"               : (0,   50,    2),
    "ScreenshotCount"          : (0,   100,   5),
    "AchievementCount"         : (0,   2000,  0),
    "PackageCount"             : (0,   50,    1),
    "DeveloperCount"           : (0,   20,    1),
    "PublisherCount"           : (0,   10,    1),
    "DemoCount"                : (0,   5,     0),
    "SteamSpyOwners"           : (0,   50_000_000, 10_000),
    "SteamSpyOwnersVariance"   : (0,   50_000_000, 5_000),
    "SteamSpyPlayersEstimate"  : (0,   50_000_000, 5_000),
    "SteamSpyPlayersVariance"  : (0,   50_000_000, 2_000),
    "AchievementHighlightedCount": (0, 200, 0),
}
FORM_BOOL = [
    "IsFree","FreeVerAvail","PurchaseAvail","SubscriptionAvail",
    "PlatformLinux","PlatformMac",
    "PCReqsHaveMin","PCReqsHaveRec",
    "CategorySinglePlayer","CategoryMultiplayer","CategoryCoop",
    "CategoryMMO","CategoryInAppPurchase","CategoryVRSupport",
    "GenreIsIndie","GenreIsAction","GenreIsAdventure","GenreIsCasual",
    "GenreIsStrategy","GenreIsRPG","GenreIsSimulation","GenreIsEarlyAccess",
    "GenreIsFreeToPlay","GenreIsSports","GenreIsRacing",
    "GenreIsMassivelyMultiplayer","ControllerSupport",
]

BINARY_FLAGS = [
    "IsFree","FreeVerAvail","PurchaseAvail","SubscriptionAvail",
    "ControllerSupport","PlatformLinux","PlatformMac",
    "PCReqsHaveMin","PCReqsHaveRec","LinuxReqsHaveMin","LinuxReqsHaveRec",
    "MacReqsHaveMin","MacReqsHaveRec","CategorySinglePlayer",
    "CategoryMultiplayer","CategoryCoop","CategoryMMO",
    "CategoryInAppPurchase","CategoryIncludeSrcSDK",
    "CategoryIncludeLevelEditor","CategoryVRSupport",
    "GenreIsNonGame","GenreIsIndie","GenreIsAction","GenreIsAdventure",
    "GenreIsCasual","GenreIsStrategy","GenreIsRPG","GenreIsSimulation",
    "GenreIsEarlyAccess","GenreIsFreeToPlay","GenreIsSports",
    "GenreIsRacing","GenreIsMassivelyMultiplayer",
]

# ─────────────────────────────────────────────────────────────────
# TEXT CLEANING
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def _get_nlp_tools():
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    for pkg in ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass
    return WordNetLemmatizer(), set(stopwords.words("english"))

_HTML_RE    = re.compile(r"<[^>]+>")
_URL_RE     = re.compile(r"http\S+|www\.\S+")
_PUNCT_RE   = re.compile(r"[^a-zA-Z\s]")
_SPACE_RE   = re.compile(r"\s+")


def _clean_text(text: str) -> str:
    _lemmatizer, _stop_words = _get_nlp_tools()
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = text.lower()
    text = _PUNCT_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    tokens = [
        _lemmatizer.lemmatize(t)
        for t in text.split()
        if t not in _stop_words and len(t) > 2
    ]
    return " ".join(tokens)


def _safe_normalize(X):
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return X / norms


# ─────────────────────────────────────────────────────────────────
# CACHED RESOURCE LOADERS
# ─────────────────────────────────────────────────────────────────
@st.cache_resource
def _load_nlp_models():
    tv = os.path.join(MODELS_DIR, "tfidf_vectorizers.pkl")
    sv = os.path.join(MODELS_DIR, "svd_models.pkl")
    if not (os.path.exists(tv) and os.path.exists(sv)):
        return None, None
    return joblib.load(tv), joblib.load(sv)


@st.cache_resource
def _load_scaler():
    sp = os.path.join(MODELS_DIR, "scaler.pkl")
    if not os.path.exists(sp):
        return None
    return joblib.load(sp)

@st.cache_resource
def _load_iqr_bounds():
    path = os.path.join(MODELS_DIR, "iqr_bounds.pkl")
    if not os.path.exists(path):
        return None
    return joblib.load(path)

@st.cache_resource
def _load_model(name):
    return joblib.load(os.path.join(MODELS_DIR, MODEL_FILES[name]))


def _model_exists(name):
    return os.path.exists(os.path.join(MODELS_DIR, MODEL_FILES[name]))


def _get_feature_names(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    return None


def _align(model, X: pd.DataFrame) -> pd.DataFrame:
    expected = _get_feature_names(model)
    if expected is None:
        return X
    X = X.copy()
    for c in expected:
        if c not in X.columns:
            X[c] = 0.0
    return X[expected]


def _compute_metrics(model, X_tr, y_tr, X_te, y_te):
    """Evaluate on raw RecommendationCount — no log transform."""
    mean_squared_error, mean_absolute_error, r2_score = _sklearn_metrics()
    X_tr = _align(model, X_tr)
    X_te = _align(model, X_te)
    p_tr = model.predict(X_tr)
    p_te = model.predict(X_te)

    def _m(y_true, y_pred):
        return dict(
            rmse=np.sqrt(mean_squared_error(y_true, y_pred)),
            mae =mean_absolute_error(y_true, y_pred),
            r2  =r2_score(y_true, y_pred),
        )
    return _m(y_tr, p_tr), _m(y_te, p_te), p_tr, p_te


# ─────────────────────────────────────────────────────────────────
# CORE PIPELINE: raw row dict → feature vector
# ─────────────────────────────────────────────────────────────────
def _preprocess_row(raw: dict, tfidf_vecs, svd_mods, scaler, iqr_bounds=None) -> pd.DataFrame:
    """
    Full mirror of preprocess.py + nlp_features.py for a single raw row.
    Returns a one-row DataFrame of processed + scaled features.
    Predictions are on raw RecommendationCount (no log transform).
    """

    def flt(k, default=0.0):
        v = raw.get(k, default)
        try:
            return float(v) if v not in (None, "", "nan", float("nan")) else default
        except Exception:
            return default

    def txt(k):
        v = raw.get(k, "")
        return str(v) if v not in (None, float("nan")) else ""

    # ── 1. Date features ──────────────────────────────────────
    try:
        rd = pd.to_datetime(txt("ReleaseDate"), errors="coerce")
    except Exception:
        rd = pd.NaT

    release_year  = float(rd.year)  if pd.notna(rd) else 2020.0
    release_month = float(rd.month) if pd.notna(rd) else 6.0
    game_age_days = float((pd.Timestamp.today() - rd).days) if pd.notna(rd) else 1000.0

    # ── 2. Price / free features ───────────────────────────────
    price_initial = flt("PriceInitial", 0.0)
    price_final   = flt("PriceFinal",   0.0)
    is_free       = flt("IsFree", 0.0)

    discount_ratio      = float(np.clip((price_initial - price_final) / (price_initial + 1e-9), 0, 1))
    is_effectively_free = float((price_initial == 0) or (is_free == 1))

    # ── 3. Metacritic / language / presence flags ──────────────
    metacritic     = flt("Metacritic", 0.0)
    has_metacritic = float(metacritic > 0)

    lang_str      = txt("SupportedLanguages")
    num_languages = float(len([w for w in lang_str.split() if len(w) > 2]))

    has_website        = float(bool(txt("Website").strip()))
    has_support_email  = float(bool(txt("SupportEmail").strip()))
    has_support_url    = float(bool(txt("SupportURL").strip()))
    has_legal_notice   = float(len(txt("LegalNotice").strip())      > 1)
    has_reviews_text   = float(len(txt("Reviews").strip())          > 5)
    has_pc_min_reqs    = float(len(txt("PCMinReqsText").strip())    > 5)
    has_pc_rec_reqs    = float(len(txt("PCRecReqsText").strip())    > 5)
    has_linux_min_reqs = float(len(txt("LinuxMinReqsText").strip()) > 5)
    has_mac_min_reqs   = float(len(txt("MacMinReqsText").strip())   > 5)
    has_drm            = float(len(txt("DRMNotice").strip())        > 1)
    has_ext_account    = float(len(txt("ExtUserAcctNotice").strip()) > 1)

    about_length  = float(len(txt("AboutText")))
    short_length  = float(len(txt("ShortDescrip")))
    detail_length = float(len(txt("DetailedDescrip")))

    # ── 4. SteamSpy log transforms ────────────────────────────
    ss_own    = flt("SteamSpyOwners",          0)
    ss_ownv   = flt("SteamSpyOwnersVariance",  0)
    ss_play   = flt("SteamSpyPlayersEstimate", 0)
    ss_playv  = flt("SteamSpyPlayersVariance", 0)
    ss_own_log   = float(np.log1p(ss_own))
    ss_ownv_log  = float(np.log1p(ss_ownv))
    ss_play_log  = float(np.log1p(ss_play))
    ss_playv_log = float(np.log1p(ss_playv))

    # ── 5. NO_IQR log transforms ──────────────────────────────
    req_age     = float(np.log1p(flt("RequiredAge",    0)))
    demo_cnt    = float(np.log1p(flt("DemoCount",      0)))
    dev_cnt     = float(np.log1p(flt("DeveloperCount", 1)))
    dlc_cnt_log = float(np.log1p(flt("DLCCount",       0)))
    pkg_cnt     = float(np.log1p(flt("PackageCount",   1)))
    pub_cnt     = float(np.log1p(flt("PublisherCount", 1)))

    ach_count   = flt("AchievementCount", 0)
    movie_count = flt("MovieCount",       0)


    # ── 6. Interaction features ───────────────────────────────
    price_per_language     = price_final / (num_languages + 1)
    metacritic_x_age       = has_metacritic * game_age_days
    owners_per_achievement = ss_own_log / (ach_count + 1)
    dlc_x_owners           = dlc_cnt_log * ss_own_log
    movie_x_owners         = movie_count  * ss_own_log

    # ── 7. Assemble numeric row dict ──────────────────────────
    row_dict = {
        "RequiredAge"                  : req_age,
        "DemoCount"                    : demo_cnt,
        "DeveloperCount"               : dev_cnt,
        "DLCCount"                     : dlc_cnt_log,
        "Metacritic"                   : metacritic,
        "MovieCount"                   : movie_count,
        "PackageCount"                 : pkg_cnt,
        "PublisherCount"               : pub_cnt,
        "ScreenshotCount"              : flt("ScreenshotCount", 0),
        "SteamSpyOwners"               : ss_own,
        "SteamSpyOwnersVariance"       : ss_ownv,
        "SteamSpyPlayersEstimate"      : ss_play,
        "SteamSpyPlayersVariance"      : ss_playv,
        "AchievementCount"             : ach_count,
        "AchievementHighlightedCount"  : flt("AchievementHighlightedCount", 0),
        "PriceInitial"                 : price_initial,
        "PriceFinal"                   : price_final,
        "release_year"                 : release_year,
        "release_month"                : release_month,
        "game_age_days"                : game_age_days,
        "num_languages"                : num_languages,
        "about_length"                 : about_length,
        "short_length"                 : short_length,
        "detail_length"                : detail_length,
        "SteamSpyOwners_log"           : ss_own_log,
        "SteamSpyOwnersVariance_log"   : ss_ownv_log,
        "SteamSpyPlayersEstimate_log"  : ss_play_log,
        "SteamSpyPlayersVariance_log"  : ss_playv_log,
        "discount_ratio"               : discount_ratio,
        "is_effectively_free"          : is_effectively_free,
        "has_metacritic"               : has_metacritic,
        "has_website"                  : has_website,
        "has_support_email"            : has_support_email,
        "has_support_url"              : has_support_url,
        "has_legal_notice"             : has_legal_notice,
        "has_reviews_text"             : has_reviews_text,
        "has_pc_min_reqs"              : has_pc_min_reqs,
        "has_pc_rec_reqs"              : has_pc_rec_reqs,
        "has_linux_min_reqs"           : has_linux_min_reqs,
        "has_mac_min_reqs"             : has_mac_min_reqs,
        "has_drm"                      : has_drm,
        "has_ext_account"              : has_ext_account,
        "price_per_language"           : price_per_language,
        "metacritic_x_age"             : metacritic_x_age,
        "owners_per_achievement"       : owners_per_achievement,
        "dlc_x_owners"                 : dlc_x_owners,
        "movie_x_owners"               : movie_x_owners,
    }

    for bf in BINARY_FLAGS:
        row_dict[bf] = flt(bf, 0.0)

    feat_df = pd.DataFrame([row_dict])
    # ── 8. IQR clipping ─────────────────────────────
    if iqr_bounds is not None:
        for col, bounds in iqr_bounds.items():

            if col in feat_df.columns:

                # if saved as dict
                if isinstance(bounds, dict):
                    lower = bounds["lower"]
                    upper = bounds["upper"]

                # if saved as tuple/list
                else:
                    lower, upper = bounds

                feat_df[col] = feat_df[col].clip(lower=lower, upper=upper)
    # ── 8. Scale continuous features (if scaler available) ────
    if scaler is not None:
        scaler_cols = [c for c in scaler.feature_names_in_ if c in feat_df.columns] \
                      if hasattr(scaler, "feature_names_in_") \
                      else [c for c in CONT_FEAT_COLS_FOR_SCALING if c in feat_df.columns]
        if scaler_cols:
            feat_df[scaler_cols] = scaler.transform(feat_df[scaler_cols])

    # ── 9. NLP / LSA features ─────────────────────────────────
    if tfidf_vecs is not None and svd_mods is not None:
        lsa_parts = []
        for key, col in NLP_FIELD_MAP.items():
            if key not in tfidf_vecs or key not in svd_mods:
                continue
            raw_text  = txt(col)
            cleaned   = _clean_text(raw_text)
            vec       = tfidf_vecs[key]
            svd_model = svd_mods[key]
            tfidf_mat = vec.transform([cleaned])
            lsa_vec   = svd_model.transform(tfidf_mat)
            lsa_vec   = _safe_normalize(lsa_vec)
            n_comp    = lsa_vec.shape[1]
            col_names = [f"lsa_{key}_{j}" for j in range(n_comp)]
            lsa_parts.append(pd.DataFrame(lsa_vec, columns=col_names))

        if lsa_parts:
            lsa_df  = pd.concat(lsa_parts, axis=1)
            feat_df = pd.concat([feat_df.reset_index(drop=True),
                                  lsa_df.reset_index(drop=True)], axis=1)

    return feat_df


# ─────────────────────────────────────────────────────────────────
# PAGE CONFIG & STYLES
# ─────────────────────────────────────────────────────────────────
st.set_page_config(page_title="SteamML · Predict", page_icon="🎯", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');
:root{
  --bg:#0d0f14;--surface:#13161e;--surface2:#1a1e2b;--border:#252a38;
  --accent:#5b8df6;--accent2:#f65b8d;--accent3:#5bf6c8;--accent4:#f6c85b;
  --text:#e8eaf2;--muted:#6b7280;
  --mono:'Space Mono',monospace;--sans:'DM Sans',sans-serif;
}
html,body,[data-testid="stAppViewContainer"]{background:var(--bg)!important;color:var(--text)!important;font-family:var(--sans)!important;}
[data-testid="stSidebar"]{background:var(--surface)!important;border-right:1px solid var(--border)!important;}
[data-testid="stSidebar"] *{color:var(--text)!important;}
header[data-testid="stHeader"]{background:transparent!important;}
#MainMenu,footer{visibility:hidden;}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] select,
div[data-testid="stTextInput"] input,
div[data-testid="stTextArea"] textarea{
    background:var(--surface2)!important;color:var(--text)!important;
    border:1px solid var(--border)!important;border-radius:6px!important;
    font-family:var(--mono)!important;font-size:11px!important;}

[data-testid="stTabs"] button{font-family:var(--mono)!important;font-size:11px!important;color:var(--muted)!important;}
[data-testid="stTabs"] button[aria-selected="true"]{color:var(--accent)!important;border-bottom-color:var(--accent)!important;}

[data-testid="stMetric"]{background:var(--surface)!important;border:1px solid var(--border)!important;border-radius:10px!important;padding:14px!important;}
[data-testid="stMetricLabel"]{color:var(--muted)!important;font-size:11px!important;}
[data-testid="stMetricValue"]{color:var(--text)!important;}

.ph{background:linear-gradient(135deg,#0d0f14,#111827,#0d1420);border:1px solid var(--border);
    border-left:4px solid var(--accent);border-radius:12px;padding:28px 36px;margin-bottom:24px;}
.ph h1{font-size:22px;font-weight:600;margin:0 0 4px;color:var(--text);}
.ph p{font-size:12px;color:var(--muted);margin:0;}
.sec{display:flex;align-items:center;gap:10px;margin:20px 0 12px;padding-bottom:8px;border-bottom:1px solid var(--border);}
.sec-dot{width:7px;height:7px;border-radius:50%;flex-shrink:0;}
.sec-lbl{font-family:var(--mono);font-size:10px;letter-spacing:2px;text-transform:uppercase;color:var(--text);}
.result-box{background:linear-gradient(135deg,#0d0f14,#111827);border:1px solid var(--accent3);
    border-radius:12px;padding:28px;text-align:center;margin-top:20px;}
.result-box .big{font-size:52px;font-weight:700;font-family:var(--mono);color:var(--accent3);line-height:1;}
.result-box .sub{font-size:11px;color:var(--muted);margin-top:6px;}
.pipeline-step{background:var(--surface);border:1px solid var(--border);border-radius:8px;
    padding:10px 16px;margin:4px 0;font-size:11px;font-family:var(--mono);color:var(--muted);}
.pipeline-step.done{border-left:3px solid var(--accent3);color:var(--accent3);}
.pipeline-step.err{border-left:3px solid #f65b8d;color:#f65b8d;}
.tip{background:#13161e;border:1px solid #252a38;border-radius:8px;padding:10px 14px;
    font-size:11px;color:#6b7280;margin-bottom:12px;}
.stButton>button{background:var(--accent)!important;color:#0d0f14!important;border:none!important;
    border-radius:8px!important;font-family:var(--mono)!important;font-size:12px!important;
    letter-spacing:1px!important;padding:12px 28px!important;font-weight:700!important;width:100%!important;}
.log-box{background:#080a0e;border:1px solid var(--border);border-radius:8px;padding:14px 18px;
    font-family:monospace;font-size:11px;color:var(--accent3);white-space:pre-wrap;
    max-height:380px;overflow-y:auto;line-height:1.8;}
.model-card{background:var(--surface);border:1px solid var(--border);border-radius:12px;
    padding:18px 22px;margin-bottom:12px;}
.model-card h3{margin:0 0 6px;font-size:14px;font-family:var(--mono);color:var(--text);}
.model-card p{margin:0;font-size:11px;color:var(--muted);line-height:1.7;}
.badge{display:inline-block;padding:2px 10px;border-radius:20px;font-size:10px;
    font-family:var(--mono);font-weight:700;margin-right:6px;}
.status-ok{color:#5bf6c8;font-family:monospace;font-size:11px;}
.status-no{color:#6b7280;font-family:monospace;font-size:11px;}
.warn-box{background:#13161e;border:1px solid #f6c85b44;border-left:3px solid #f6c85b;
    border-radius:8px;padding:10px 14px;font-size:11px;color:#f6c85b;margin-bottom:12px;}
.info-pill{display:inline-block;padding:3px 12px;border-radius:20px;font-size:10px;
    font-family:var(--mono);background:#1a1e2b;border:1px solid var(--border);color:var(--muted);margin-right:6px;}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────
tfidf_vecs, svd_mods = _load_nlp_models()
scaler               = _load_scaler()
iqr_bounds           = _load_iqr_bounds()
nlp_ok               = tfidf_vecs is not None
scaler_ok            = scaler is not None
saved_models         = [n for n in MODEL_FILES if _model_exists(n)]

with st.sidebar:
    st.markdown(
        "<div style='font-family:monospace;font-size:18px;font-weight:700;"
        "color:#5b8df6;padding:8px 0 20px'>🎮 SteamML</div>",
        unsafe_allow_html=True,
    )
    st.page_link("app.py",                label="⬡  Dashboard")
    st.page_link("pages/model_page.py",   label="⬡  Models")
    st.markdown("---")

    def _dot(ok): return ("●", "#5bf6c8") if ok else ("○", "#6b7280")

    d, c = _dot(nlp_ok)
    st.markdown(f"<div style='font-size:12px;line-height:2.2'>"
                f"<span style='color:{c}'>{d}</span>&nbsp;NLP models {'loaded ✓' if nlp_ok else 'not found'}<br>",
                unsafe_allow_html=True)
    d, c = _dot(scaler_ok)
    st.markdown(f"<span style='color:{c}'>{d}</span>&nbsp;Scaler {'loaded ✓' if scaler_ok else 'not found (predictions still work)'}<br>",
                unsafe_allow_html=True)
    d, c = _dot(bool(saved_models))
    st.markdown(
        f"<span style='color:{c}'>{d}</span>&nbsp;{len(saved_models)} / {len(MODEL_FILES)} models saved<br>"
        f"<span style='color:#4C8EDA'>●</span>&nbsp;Target: raw RecommendationCount</div>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────
st.markdown("""<div class="ph">
    <h1>🎯  SteamML · Predict &amp; Compare Models</h1>
    <p>Predict new game recommendations · Feature selection · Compare models
    &nbsp;·&nbsp; <span style="color:#5bf6c8;font-family:monospace;font-size:11px">
    Models: DecisionTree · RandomForest · Bagging &nbsp;|&nbsp; Target: raw RecommendationCount</span></p>
</div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────────────────────────
tab_predict, = st.tabs([
    "🎯  PREDICT NEW GAME",
])


# ══════════════════════════════════════════════════════════════════
# TAB 1 — PREDICT NEW GAME
# ══════════════════════════════════════════════════════════════════
with tab_predict:
    if not saved_models:
        st.error("⚠️  No trained models found. Please upload your pre-trained model .pkl files to the ./models/ directory.")
        st.stop()

    if not nlp_ok:
        st.markdown(
            "<div class='warn-box'>⚠️  NLP models not found in ./models/. "
            "LSA text features will be zero. Run the NLP preprocessing pipeline first for best accuracy.</div>",
            unsafe_allow_html=True,
        )
    if not scaler_ok:
        st.markdown(
            "<div class='warn-box'>⚠️  Scaler (scaler.pkl) not found in ./models/. "
            "Continuous features will NOT be scaled — retrain preprocessing to save scaler.</div>",
            unsafe_allow_html=True,
        )

    # ── Model selector ─────────────────────────────────────────
    col_ms, col_info = st.columns([2, 3], gap="large")
    with col_ms:
        sel_model = st.selectbox("Model", saved_models, key="pred_model_tab")
    with col_info:
        mc = MODEL_COLORS.get(sel_model, "#5b8df6")
        pred_model = _load_model(sel_model)
        feat_names = _get_feature_names(pred_model)
        n_feats    = len(feat_names) if feat_names else "?"
        st.markdown(
            f"<div style='background:var(--surface);border:1px solid var(--border);"
            f"border-left:4px solid {mc};border-radius:8px;padding:12px 16px;margin-top:22px;"
            f"font-size:11px;color:var(--muted);font-family:var(--mono)'>"
            f"<span style='color:{mc};font-weight:700'>{sel_model}</span> · "
            f"{n_feats} features · predicts raw RecommendationCount (no log transform)"
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Input tabs ─────────────────────────────────────────────
    itab_form, itab_paste, itab_upload = st.tabs([
        "📝  FILL FORM",
        "📋  PASTE CSV ROW",
        "📁  UPLOAD CSV FILE",
    ])

    raw_input: dict | None = None

    # ── TAB A: Structured form ─────────────────────────────────
    with itab_form:
        st.markdown(
            "<div class='tip'>Fill in the game data below. Text fields (descriptions, "
            "requirements) are used for NLP/LSA features. Leave unknown fields at defaults.</div>",
            unsafe_allow_html=True,
        )
        form_data = {}

        st.markdown('<div class="sec"><div class="sec-dot" style="background:#f6c85b"></div>'
                    '<div class="sec-lbl">Game Identity &amp; Text</div></div>', unsafe_allow_html=True)
        ct1, ct2 = st.columns(2)
        with ct1:
            form_data["ResponseName"]       = st.text_input("Game Name",       value="My Awesome Game", key="f_name")
            form_data["ReleaseDate"]         = st.text_input("Release Date",    value="2022-06-15",      key="f_date")
            form_data["SupportedLanguages"]  = st.text_input("Supported Languages (space-sep)",
                                                              value="English French German Spanish", key="f_lang")
            form_data["Website"]             = st.text_input("Website URL",     value="", key="f_web")
            form_data["SupportEmail"]        = st.text_input("Support Email",   value="", key="f_email")
        with ct2:
            form_data["AboutText"]           = st.text_area("About Text",        value="", height=80,  key="f_about")
            form_data["ShortDescrip"]        = st.text_area("Short Description", value="", height=60,  key="f_short")

        form_data["DetailedDescrip"]         = st.text_area("Detailed Description", value="", height=100, key="f_detail")
        form_data["Reviews"]                 = st.text_area("Reviews Text",          value="", height=60,  key="f_reviews")

        pc1, pc2 = st.columns(2)
        with pc1:
            form_data["PCMinReqsText"]       = st.text_area("PC Min Requirements",
                                                             value="OS: Windows 10\nCPU: Intel i3\nRAM: 4 GB",
                                                             height=70, key="f_pcmin")
        with pc2:
            form_data["PCRecReqsText"]       = st.text_area("PC Rec Requirements",
                                                             value="OS: Windows 11\nCPU: Intel i7\nRAM: 16 GB",
                                                             height=70, key="f_pcrec")

        st.markdown('<div class="sec"><div class="sec-dot" style="background:#5b8df6"></div>'
                    '<div class="sec-lbl">Numeric Attributes</div></div>', unsafe_allow_html=True)
        num_keys = list(FORM_NUMERIC.keys())
        for row_chunk in [num_keys[i:i+4] for i in range(0, len(num_keys), 4)]:
            cols_n = st.columns(len(row_chunk))
            for col_w, feat in zip(cols_n, row_chunk):
                mn, mx, dv = FORM_NUMERIC[feat]
                form_data[feat] = col_w.number_input(feat,
                    min_value=float(mn), max_value=float(mx), value=float(dv),
                    key=f"form_{feat}")

        st.markdown('<div class="sec"><div class="sec-dot" style="background:#5bf6c8"></div>'
                    '<div class="sec-lbl">Flags &amp; Categories</div></div>', unsafe_allow_html=True)
        for brow in [FORM_BOOL[i:i+5] for i in range(0, len(FORM_BOOL), 5)]:
            bcols = st.columns(len(brow))
            for bcol, bf in zip(bcols, brow):
                form_data[bf] = int(bcol.checkbox(bf, value=False, key=f"form_{bf}"))

        for c in RAW_COLS:
            if c not in form_data:
                form_data[c] = ""

        _, btn_col, _ = st.columns([2, 2, 2])
        with btn_col:
            if st.button("🎯  PREDICT FROM FORM", key="btn_form"):
                raw_input = form_data

    # ── TAB B: Paste CSV ───────────────────────────────────────
    with itab_paste:
        st.markdown(
            "<div class='tip'>"
            "Paste either:<br>"
            "① A header row + one data row (comma-separated, original raw columns)<br>"
            "② Just one data row — matched positionally to the expected schema"
            "</div>",
            unsafe_allow_html=True,
        )
        example_header = ",".join(RAW_COLS)
        pasted = st.text_area(
            "Paste CSV here",
            height=180,
            placeholder=f"Paste header + data row:\n{example_header}\n\n0,0,,,2022-06-01,0,0,1,0,...",
            key="paste_area",
        )
        _, btn_col2, _ = st.columns([2, 2, 2])
        with btn_col2:
            if st.button("🎯  PREDICT FROM PASTE", key="btn_paste"):
                if not pasted.strip():
                    st.error("Please paste some CSV content first.")
                else:
                    try:
                        df_paste = pd.read_csv(io.StringIO(pasted.strip()))
                        if df_paste.shape[0] == 0:
                            vals = list(next(iter(
                                pd.read_csv(io.StringIO(pasted.strip()), header=None).itertuples(index=False)
                            )))
                            df_paste = pd.DataFrame([vals], columns=RAW_COLS[:len(vals)])
                        raw_input = df_paste.iloc[0].to_dict()
                    except Exception as e:
                        st.error(f"Could not parse CSV: {e}")

    # ── TAB C: Upload CSV ──────────────────────────────────────
    with itab_upload:
        st.markdown(
            "<div class='tip'>"
            "Upload a CSV file with the same columns as <code>train_data.csv</code> (raw, before preprocessing). "
            "</div>",
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader("Upload CSV (one game row)", type=["csv"], key="upload_csv")
        if uploaded is not None:
            try:
                df_up = pd.read_csv(uploaded)
                st.success(f"File loaded · {df_up.shape[0]} rows · {df_up.shape[1]} columns")
               
                st.dataframe(df_up.head(3), use_container_width=True)
                _, btn_col3, _ = st.columns([2, 2, 2])
                with btn_col3:
                    if st.button("🎯  PREDICT FROM FILE", key="btn_upload"):
                        raw_input = df_up
            except Exception as e:
                st.error(f"Could not read file: {e}")

    # ── PREDICTION EXECUTION ───────────────────────────────────
    if raw_input is not None:
        st.markdown("---")
        st.markdown('<div class="sec"><div class="sec-dot" style="background:#5bf6c8"></div>'
                    '<div class="sec-lbl">Pipeline Execution</div></div>', unsafe_allow_html=True)

        _steps: list[tuple[str, str]] = []
        success   = False
        raw_pred  = 0
        X_new     = None

        def _render_steps(steps):
            parts = []
            for msg, kind in steps:
                if kind == "done":
                    style = "border-left:3px solid #5bf6c8;color:#5bf6c8"
                    icon  = "✓"
                elif kind == "warn":
                    style = "border-left:3px solid #f6c85b;color:#f6c85b"
                    icon  = "⚠"
                else:
                    style = "border-left:3px solid #f65b8d;color:#f65b8d"
                    icon  = "✗"
                safe_msg = str(msg).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                parts.append(
                    f'<div class="pipeline-step" style="{style}">{icon} {safe_msg}</div>'
                )
            pipeline_placeholder.markdown("\n".join(parts), unsafe_allow_html=True)

        pipeline_placeholder = st.empty()

        try:
            _steps.append(("Date engineering (release_year / month / game_age_days)", "done"))
            _steps.append(("Numeric feature engineering (discount_ratio, log transforms, interactions…)", "done"))

            if nlp_ok:
                _steps.append(("TF-IDF + LSA applied to text fields", "done"))
            else:
                _steps.append(("NLP models missing — LSA features set to 0", "warn"))
            if iqr_bounds is not None:
                _steps.append(("IQR clipping applied using saved iqr_bounds.pkl", "done"))
            else:
                _steps.append(("IQR bounds not found — clipping skipped", "warn"))
            if scaler_ok:
                _steps.append(("StandardScaler loaded — continuous features will be scaled", "done"))
            else:
                _steps.append(("Scaler (scaler.pkl) not found — features will not be scaled", "warn"))

            _render_steps(_steps)

            if isinstance(raw_input, pd.DataFrame):
               feat_df = pd.concat([
                  _preprocess_row(row.to_dict(), tfidf_vecs, svd_mods, scaler, iqr_bounds)
                  for _, row in raw_input.iterrows()
               ], ignore_index=True)
            else:
               feat_df = _preprocess_row(raw_input, tfidf_vecs, svd_mods, scaler, iqr_bounds)
            _steps.append((f"Feature vector assembled — {feat_df.shape[1]} columns before alignment", "done"))
            _render_steps(_steps)

            X_new = _align(pred_model, feat_df)
            _steps.append((f"Feature alignment → {X_new.shape[1]} features matched to model", "done"))
            _render_steps(_steps)

            # Raw count prediction — no expm1 needed (regression.py trains on raw counts)
            preds = np.maximum(np.round(pred_model.predict(X_new)).astype(int), 0)
            if len(preds) == 1:
              raw_pred = int(preds[0])
            else:
              raw_pred = int(preds[0])
              result_df = pd.DataFrame({"Row": range(1, len(preds)+1), "Predicted_Recommendations": preds})           
              st.dataframe(result_df, use_container_width=True)

              csv_data = result_df.to_csv(index=False).encode("utf-8")

              st.download_button(
                label="⬇ Download Predictions CSV",
                data=csv_data,
                file_name="predictions.csv",
                mime="text/csv",
              )

              if isinstance(raw_input, pd.DataFrame) and TARGET in raw_input.columns:

                    actual = raw_input[TARGET].values
                    _mse_fn, _mae_fn, _r2_fn = _sklearn_metrics()
                    r2   = _r2_fn(actual, preds)
                    mse  = _mse_fn(actual, preds)
                    rmse = np.sqrt(mse)
                    mae  = _mae_fn(actual, preds)

                    m1, m2, m3, m4 = st.columns(4)

                    m1.metric("R² Score", f"{r2:.4f}")
                    m2.metric("MSE", f"{mse:,.2f}")
                    m3.metric("RMSE", f"{rmse:,.2f}")
                    m4.metric("MAE", f"{mae:,.2f}")
                    st.markdown(
                        f"<div style='background:#13161e;border:1px solid #5bf6c8;border-radius:10px;"
                        f"padding:16px 20px;margin-top:12px;text-align:center'>"
                        f"<div style='font-size:11px;color:#6b7280;font-family:monospace'>R² Score vs Actual</div>"
                        f"<div style='font-size:36px;font-weight:700;color:#5bf6c8;font-family:monospace'>{r2:.4f}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            _steps.append((f"Prediction complete: {raw_pred:,} raw recommendations", "done"))
            _render_steps(_steps)
            success = True

        except Exception as e:
            _steps.append((f"ERROR: {e}", "err"))
            _render_steps(_steps)
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())

        if success:
            mc = MODEL_COLORS.get(sel_model, "#5bf6c8")
            st.markdown(
                f"<div class='result-box'>"
                f"<div style='font-size:11px;color:var(--muted);font-family:var(--mono);"
                f"margin-bottom:10px'>{sel_model} · raw RecommendationCount</div>"
                f"<div class='big'>{raw_pred:,}</div>"
                f"<div class='sub'>predicted Steam recommendations</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

            with st.expander("🔍  Show processed feature vector"):
                st.dataframe(X_new.T.rename(columns={0: "value"}), use_container_width=True)