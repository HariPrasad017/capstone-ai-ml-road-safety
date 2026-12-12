"""Road Safety Intelligence dashboard. Run from this folder:  streamlit run app.py"""
import streamlit as st

import data as d
import theme as t
import views_data
import views_models

st.set_page_config(page_title="Road Safety Intelligence - India", page_icon="🚧", layout="wide")
t.inject()

root = str(d.ROOT)
df, source, error = d.load_records(root)

st.markdown("""<div class="gantry">
<div class="sign"><h1>Road Safety Intelligence: India</h1>
<p>Accident analysis, model testing and risk review. Applied AI and ML capstone.</p></div>
<div class="verdict"><b>Caution: no reliable severity predictor</b>
<span>Every trained model performs at or near chance, and the dataset appears synthetic.
Read the patterns here as descriptions of this data, not of Indian roads.</span></div>
</div><div class="lane"></div>""", unsafe_allow_html=True)

VIEWS = ["Control room", "Accident investigation", "Model test track", "Ensemble workshop", "Risk review desk"]
view = st.radio("Section", VIEWS, horizontal=True, label_visibility="collapsed", key="nav")

# A state clicked on the state board is applied here, before the filter widget exists.
if "pending_state" in st.session_state:
    st.session_state["f_State Name"] = [st.session_state.pop("pending_state")]
    st.session_state["click_gen"] = st.session_state.get("click_gen", 0) + 1
# Keep filter choices while visiting sections that do not draw the filter widgets.
for column, _ in views_data.FILTERS:
    if f"f_{column}" in st.session_state:
        st.session_state[f"f_{column}"] = st.session_state[f"f_{column}"]

if view in VIEWS[:2]:
    if df is None:
        st.error(error)
        st.info("Place the dashboard folder inside your project folder, next to part1 to part4.")
    else:
        filtered, any_state = views_data.filter_bar(df)
        if view == VIEWS[0]:
            views_data.overview(filtered, any_state)
        else:
            views_data.investigate(filtered)
else:
    st.caption("Recorded results from the completed study. Dataset filters do not apply here.")
    if view == VIEWS[2]:
        views_models.supervised(root)
    elif view == VIEWS[3]:
        views_models.ensembles(root)
    else:
        views_models.assessor(root, df)

st.markdown('<div class="lane"></div>', unsafe_allow_html=True)
st.caption(f"Data source: {source or 'not found'} (read-only). Results source: the README and saved plots "
           "in part2 to part4. The dataset has state and city names but no coordinates, so no map is drawn.")
