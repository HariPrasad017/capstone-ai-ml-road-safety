"""Visual identity: asphalt, lane paint and Indian highway milestones."""
import plotly.graph_objects as go
import streamlit as st

INK, MUTED, GRID = "#ecebe6", "#a6a49c", "#33373d"
PANEL, ASPHALT = "#1b1d21", "#17191c"
AMBER, BLUE = "#c98a00", "#3987e5"
SEVERITY = {"Minor": "#2f9e78", "Serious": "#c98a00", "Fatal": "#e5484d"}
HEAT = [[0, "#22252a"], [0.35, "#5c4509"], [0.7, "#a87705"], [1, "#ffd24a"]]
# Milestone cap colours follow the Indian road classes in the dataset.
ROAD_CAPS = {"National Highway": "#f2b705", "State Highway": "#1e8a5a",
             "Urban Road": "#2f6fc4", "Village Road": "#e8702a"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Overpass:wght@400;600;800;900&display=swap');
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp td, .stApp th
  { font-family: 'Overpass', Bahnschrift, 'Segoe UI', sans-serif; }
.stApp { background-color:#17191c;
  background-image: radial-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
                    radial-gradient(rgba(0,0,0,.28) 1px, transparent 1px);
  background-size: 7px 7px, 11px 11px; }
header[data-testid="stHeader"] { background:transparent; }
.block-container { max-width:1280px; padding-top:2.2rem; }
h2 { font-size:1.55rem !important; font-weight:800 !important; }
h3 { font-size:1.12rem !important; font-weight:800 !important; }

.gantry { display:flex; flex-wrap:wrap; gap:18px; align-items:stretch; margin-bottom:6px; }
.sign { background:#0f6b47; border:3px solid #f4f4ee; border-radius:14px; box-shadow:0 0 0 4px #0f6b47;
  padding:14px 24px; flex:1 1 440px; margin:4px; }
.sign h1 { color:#fff; font-size:2rem; font-weight:900; margin:0; padding:0; line-height:1.15; }
.sign p { color:#e3f1ea; margin:4px 0 0; font-size:1rem; }
.verdict { flex:1 1 300px; background:#f2b705; color:#17191c; border-radius:6px; padding:12px 18px;
  border:3px solid #17191c; box-shadow:0 0 0 4px #f2b705; margin:4px; }
.verdict b { display:block; font-size:1.2rem; font-weight:900; line-height:1.2; }
.verdict span { font-size:.92rem; font-weight:600; }
.lane { height:6px; margin:16px 0 8px; border-radius:3px;
  background:repeating-linear-gradient(90deg,#f2b705 0 46px,transparent 46px 74px); }

div[role="radiogroup"] { gap:8px; }
.st-key-nav div[role="radiogroup"] label { background:#22252a; border:1px solid #3a3e45; border-bottom:4px solid #4a4e56;
  border-radius:6px; padding:9px 16px; margin:0; }
.st-key-nav div[role="radiogroup"] label:has(input:checked) { border-color:#f2b705; border-bottom-color:#f2b705; background:#2c2a1e; }
.st-key-nav div[role="radiogroup"] label p { font-weight:800; margin:0; }
.st-key-nav label:focus-within { outline:2px solid #f2b705; outline-offset:2px; }

.stones { display:flex; flex-wrap:wrap; gap:14px; margin:8px 0 18px; }
.stone { flex:1 1 150px; border-radius:60px 60px 4px 4px; overflow:hidden; background:#efeee8; color:#17191c;
  text-align:center; border-bottom:8px solid #4a4e56; }
.stone i { display:block; height:34px; background:var(--cap); }
.stone b { display:block; font-size:2rem; font-weight:900; line-height:1.1; padding-top:10px; }
.stone span { display:block; font-size:.86rem; font-weight:600; padding:0 8px 10px; }

.note { border-left:6px solid #f2b705; background:#22252a; padding:10px 16px; border-radius:0 6px 6px 0; margin:6px 0 14px; }
.matrix { border-collapse:separate; border-spacing:4px; width:100%; }
.matrix th { font-weight:600; color:#a6a49c; font-size:.85rem; padding:4px; border:0; }
.matrix td { text-align:center; padding:16px 8px; border-radius:6px; border:0; background:#22252a; }
.matrix td b { display:block; font-size:1.7rem; font-weight:900; }
.matrix td.hit { border-bottom:5px solid #2f9e78; } .matrix td.miss { border-bottom:5px solid #e5484d; }
.ticket { background:#22252a; border:1px solid #3a3e45; border-top:8px solid var(--tier); border-radius:6px;
  padding:14px 16px; height:100%; }
.ticket .tier { display:inline-block; background:var(--tier); color:#111; font-weight:900; border-radius:4px; padding:2px 10px; }
.ticket dl { margin:10px 0 0; } .ticket dt { color:#a6a49c; font-size:.82rem; } .ticket dd { margin:0 0 8px; }
@media (max-width:640px) { .sign h1 { font-size:1.45rem; } }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def style(fig: go.Figure, height=340, legend=False, **layout):
    fig.update_layout(
        height=height, paper_bgcolor=PANEL, plot_bgcolor=PANEL, showlegend=legend,
        font=dict(family="Overpass, Bahnschrift, Segoe UI, sans-serif", color=INK, size=13),
        margin=dict(l=12, r=20, t=36 if legend else 14, b=12),
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, title_text="", traceorder="normal"),
        hoverlabel=dict(bgcolor="#0f1012", font_color=INK, bordercolor=AMBER),
        **layout,
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=GRID, automargin=True)
    return fig


def show(fig, **kwargs):
    return st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False}, **kwargs)


def stones(items):
    """items: (value, label, cap colour)."""
    html = "".join(f'<div class="stone" style="--cap:{cap}"><i></i><b>{v}</b><span>{label}</span></div>'
                   for v, label, cap in items)
    st.markdown(f'<div class="stones">{html}</div>', unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)
