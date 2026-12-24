from pathlib import Path
import html
import json
import logging

import streamlit as st
from recommender import Engine, read_bundle, MODELS

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models" / "model_bundle.json"
EXPECTED = ROOT / "models" / "expected_run.json"

st.set_page_config(page_title="AnimeSpark | Discover Anime", page_icon="✦", layout="wide", initial_sidebar_state="collapsed")
st.markdown("""<style>
[data-testid="stAppViewContainer"] {background:radial-gradient(ellipse at 85% 0%,#382136 0%,#181320 42%,#100e17 80%);}
[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"], [data-testid="collapsedControl"] {display:none !important;}
.block-container {max-width:1120px;padding-top:3rem;padding-bottom:4rem;}
[data-testid="stButton"] button[kind="primary"], [data-testid="stFormSubmitButton"] button[kind="primary"] {background:#f4b3ca;color:#201324;border:0;font-weight:700;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#4b364c;}
h1 {color:#f4b3ca !important;letter-spacing:-.035em;}
</style>""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_model(path, mtime, size):
    return Engine(read_bundle(path), json.loads(EXPECTED.read_text()))

st.title("✦ Discover Anime")
try:
    engine = load_model(str(MODEL), MODEL.stat().st_mtime_ns, MODEL.stat().st_size)
except Exception:
    logging.exception("AnimeSpark model unavailable")
    st.error("Trained model unavailable. Run import_model.py with the matching V3 export.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = {}
st.session_state.history = {i:r for i,r in st.session_state.history.items() if i in engine.by_id}

labels = {"Popularity":"Popularity", "Item CF":"Collaborative Filtering", "ALS":"ALS", "Content":"Content-Based Filtering"}

def change_profile():
    st.session_state.pop("recommendations", None)

left, right = st.columns([1, 1.25], gap="large")
with left:
    st.subheader("Your Taste Profile")
    q = st.text_input("Anime title", placeholder="Naruto")
    query = q.strip().casefold()
    found = [x["id"] for x in engine.items if query in html.unescape(x["name"]).casefold()][:100] if query else []
    if found:
        chosen = st.selectbox("Anime", found, format_func=lambda i: html.unescape(engine.by_id[i]["name"]), index=None, key="anime_choice")
        if chosen is not None:
            rating = st.slider("Your rating", 1, 10, int(st.session_state.history.get(chosen, 8)), key=f"rating_{chosen}")
            if st.button("Add rating", disabled=len(st.session_state.history)>=30 and chosen not in st.session_state.history):
                st.session_state.history[chosen] = rating
                change_profile()
                st.rerun()
    elif query:
        st.warning("No matching anime")
    for i,r in list(st.session_state.history.items()):
        a,b=st.columns([5,1])
        a.text(f"{html.unescape(engine.by_id[i]['name'])} · {r}/10")
        if b.button("✕",key=f"remove_{i}"):
            del st.session_state.history[i]
            change_profile()
            st.rerun()
    if st.session_state.history and st.button("Clear profile"):
        st.session_state.history={}
        change_profile()
        st.rerun()
with right:
    st.subheader("Recommendation Preferences")
    with st.form("recommend"):
        model=st.radio("Model", MODELS, format_func=labels.get, horizontal=True,index=3)
        genres=st.multiselect("Genres",engine.genres)
        typ=st.selectbox("Anime type",["Any"]+engine.types)
        maxep=st.number_input("Maximum episodes (0 = any)",0,100000,0)
        minrat=st.slider("Minimum training rating (0 = any)",0.,10.,0.,.5)
        k=st.select_slider("Number of recommendations",options=[5,10,20,30,50],value=10)
        exclude=st.checkbox("Hide hentai genre",value=True)
        submit=st.form_submit_button("Discover Anime",type="primary",use_container_width=True)
if submit:
    try:
        rows,_=engine.recommend(model,[{"id":i,"rating":r} for i,r in st.session_state.history.items()],genres,None if typ=="Any" else typ,maxep or None,minrat or None,k,exclude)
        st.session_state.recommendations=(model,rows)
    except Exception:
        logging.exception("Recommendation failed")
        st.session_state.pop("recommendations",None)
        st.error("Recommendations unavailable")
if "recommendations" in st.session_state:
    model,rows=st.session_state.recommendations
    st.divider()
    st.header("Recommendations")
    if not rows:
        st.info("No matching anime")
    fallback_started=False
    for i,row in enumerate(rows,1):
        if not row["native"] and not fallback_started:
            st.subheader("Popularity fallback")
            fallback_started=True
        with st.container(border=True):
            st.text(f"{i:02d}  {html.unescape(row['name'])}")
