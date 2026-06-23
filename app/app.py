import streamlit as st
import pandas as pd
import pickle
import os

# ── Path Setup ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "ipl_model.pkl")
DATA_PATH  = os.path.join(BASE_DIR, "data", "processed", "feature_engineered_matches.csv")

# ── Load Model & Data ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

model = load_model()
df    = load_data()

# ── Pre-compute Win Rates ─────────────────────────────────────────────────────
win_rate_map = df.groupby("team1")["team1_win_rate"].last().to_dict()

# ── Active Teams (teams that played recently) ────────────────────────────────
ACTIVE_TEAMS = [
    "Chennai Super Kings",
    "Mumbai Indians",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Delhi Capitals",
    "Punjab Kings",
    "Rajasthan Royals",
    "Sunrisers Hyderabad",
    "Lucknow Super Giants",
    "Gujarat Titans",
]

# ── Major Venues ─────────────────────────────────────────────────────────────
VENUES = sorted([
    "Eden Gardens",
    "Wankhede Stadium",
    "M Chinnaswamy Stadium",
    "MA Chidambaram Stadium, Chepauk",
    "Arun Jaitley Stadium",
    "Rajiv Gandhi International Stadium",
    "Punjab Cricket Association IS Bindra Stadium, Mohali",
    "Narendra Modi Stadium, Ahmedabad",
    "Sawai Mansingh Stadium",
    "Himachal Pradesh Cricket Association Stadium",
    "Maharashtra Cricket Association Stadium, Pune",
    "Bharat Ratna Shri Atal Bihari Vajpayee Ekana Cricket Stadium, Lucknow",
])

# ════════════════════════════════════════════════════════════════════════════
# UI
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="IPL Win Predictor", page_icon="🏏", layout="centered")

st.title("🏏 IPL Match Win Predictor")
st.markdown("*Predict which team wins before the match starts!*")
st.divider()

# ── Team Selection ────────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    team1 = st.selectbox("🔵 Team 1", ACTIVE_TEAMS, index=0)

with col2:
    remaining = [t for t in ACTIVE_TEAMS if t != team1]
    team2 = st.selectbox("🔴 Team 2", remaining, index=1)

# ── Venue ─────────────────────────────────────────────────────────────────────
venue = st.selectbox("🏟️ Venue", VENUES)

# ── Toss ─────────────────────────────────────────────────────────────────────
toss_winner = st.radio(
    "🪙 Toss Winner",
    [team1, team2],
    horizontal=True
)
toss_advantage = 1 if toss_winner == team1 else 0

# ── Auto Win Rates ────────────────────────────────────────────────────────────
team1_win_rate = win_rate_map.get(team1, 50.0)
team2_win_rate = win_rate_map.get(team2, 50.0)

with st.expander("📊 Auto-loaded Win Rates"):
    c1, c2 = st.columns(2)
    c1.metric(f"{team1}", f"{team1_win_rate:.1f}%")
    c2.metric(f"{team2}", f"{team2_win_rate:.1f}%")

st.divider()

# ── Predict ───────────────────────────────────────────────────────────────────
if st.button("🎯 Predict Winner", use_container_width=True, type="primary"):

    if team1 == team2:
        st.error("⚠️ Please select two different teams!")
    else:
        input_df = pd.DataFrame({
            "team1":          [team1],
            "team2":          [team2],
            "venue":          [venue],
            "team1_win_rate": [team1_win_rate],
            "team2_win_rate": [team2_win_rate],
            "toss_advantage": [toss_advantage],
        })

        prediction = model.predict(input_df)[0]
        proba      = model.predict_proba(input_df)[0]

        team1_prob = round(proba[1] * 100, 1)
        team2_prob = round(proba[0] * 100, 1)

        winner = team1 if prediction == 1 else team2

        st.success(f"🏆 Predicted Winner: **{winner}**")

        st.markdown("#### Win Probability")
        col_a, col_b = st.columns(2)
        col_a.metric(team1, f"{team1_prob}%")
        col_b.metric(team2, f"{team2_prob}%")

        st.progress(int(team1_prob))

        # Key factors
        st.markdown("#### 🔍 Key Factors")
        st.markdown(f"- **Toss**: {'✅ Won by ' + winner if toss_winner == winner else '❌ Lost by ' + winner}")
        st.markdown(f"- **{team1} overall win rate**: {team1_win_rate:.1f}%")
        st.markdown(f"- **{team2} overall win rate**: {team2_win_rate:.1f}%")

st.divider()
st.caption("Built with ❤️ using Python · Scikit-learn · Streamlit | IPL 2008–2024 Data")
