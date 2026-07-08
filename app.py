import os
import json
import numpy as np
import xgboost as xgb
import streamlit as st
import plotly.graph_objects as go

#  Slider range constants 
DAILY_TIME_MIN, DAILY_TIME_MAX, DAILY_TIME_DEFAULT = 20, 100, 60
AGE_MIN,        AGE_MAX,        AGE_DEFAULT         = 18,  70,  35
INCOME_MIN,     INCOME_MAX,     INCOME_DEFAULT      = 15_000, 80_000, 45_000
INTERNET_MIN,   INTERNET_MAX,   INTERNET_DEFAULT    = 100, 300, 180

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

#  Design tokens 
BG          = "#0B0E14"
SURFACE     = "#141820"
SURFACE2    = "#1C2130"
BORDER      = "#262D3D"
TEXT        = "#E8EAED"
TEXT_DIM    = "#7A8499"
AMBER       = "#F5B841"
AMBER_DIM   = "#7A5C1E"
NEG_COLOR   = "#4A5568"   # muted slate-blue-gray for negative SHAP bars
POS_COLOR   = AMBER

#  Page config 
st.set_page_config(
    page_title="CTR Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

#  CSS 
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

/*  Reset & base  */
html, body, [class*="css"] {{
    font-family: 'IBM Plex Sans', sans-serif;
    color: {TEXT};
}}

.stApp {{
    background-color: {BG};
}}

/*  Sidebar  */
[data-testid="stSidebar"] {{
    background-color: {SURFACE} !important;
    border-right: 1px solid {BORDER} !important;
}}
[data-testid="stSidebar"] * {{
    color: {TEXT} !important;
}}

/*  Hide Streamlit chrome  */
#MainMenu, footer, header {{ visibility: hidden; }}
[data-testid="stToolbar"] {{ display: none; }}

/*  Eyebrow labels  */
.eyebrow {{
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {TEXT_DIM};
    margin-bottom: 0.75rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid {BORDER};
}}

/*  Page title  */
.page-title {{
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 1.55rem;
    font-weight: 600;
    color: {TEXT};
    letter-spacing: -0.01em;
    margin: 0;
    line-height: 1.2;
}}
.page-sub {{
    font-size: 0.8rem;
    color: {TEXT_DIM};
    margin-top: 0.3rem;
    font-weight: 400;
}}

/*  Preset buttons  */
.stButton > button {{
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em !important;
    background-color: {SURFACE2} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 4px !important;
    padding: 0.4rem 0.9rem !important;
    transition: border-color 0.15s, color 0.15s !important;
}}
.stButton > button:hover {{
    border-color: {AMBER} !important;
    color: {AMBER} !important;
    background-color: {SURFACE2} !important;
}}

/* Primary CTA */
[data-testid="stFormSubmitButton"] > button {{
    background-color: {AMBER} !important;
    color: {BG} !important;
    border: none !important;
    font-weight: 600 !important;
    letter-spacing: 0.06em !important;
    font-size: 0.78rem !important;
    border-radius: 4px !important;
    padding: 0.55rem 1.2rem !important;
    transition: opacity 0.15s !important;
}}
[data-testid="stFormSubmitButton"] > button:hover {{
    opacity: 0.88 !important;
    background-color: {AMBER} !important;
    color: {BG} !important;
}}

/*  Form container  */
div[data-testid="stForm"] {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 1.5rem 1.5rem 1rem;
}}

/*  Sliders  */
[data-testid="stSlider"] > div > div > div > div {{
    background-color: {AMBER} !important;
}}
[data-testid="stSlider"] label {{
    font-size: 0.78rem !important;
    color: {TEXT_DIM} !important;
    font-weight: 400 !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}}
[data-testid="stSlider"] [data-testid="stMarkdownContainer"] p {{
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.75rem !important;
    color: {TEXT} !important;
}}

/*  Selectbox / radio  */
[data-testid="stSelectbox"] label,
[data-testid="stRadio"] label,
.stRadio > div > label {{
    font-size: 0.78rem !important;
    color: {TEXT_DIM} !important;
    font-weight: 400 !important;
}}
[data-testid="stSelectbox"] > div > div {{
    background-color: {SURFACE2} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 4px !important;
    color: {TEXT} !important;
    font-size: 0.8rem !important;
}}
[data-testid="stSelectbox"] > div > div:focus-within {{
    border-color: {AMBER} !important;
    box-shadow: none !important;
}}

/* Radio buttons */
[data-testid="stRadio"] > div {{
    gap: 0.5rem;
}}
[data-testid="stRadio"] input[type="radio"]:checked + div p {{
    color: {AMBER} !important;
    font-weight: 600 !important;
}}

/*  Probability display  */
.prob-container {{
    background-color: {SURFACE};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 2rem 2rem 1.5rem;
}}
.prob-eyebrow {{
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: {TEXT_DIM};
    margin-bottom: 0.75rem;
}}
.prob-number {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 4.5rem;
    font-weight: 600;
    color: {AMBER};
    line-height: 1;
    letter-spacing: -0.02em;
}}
.prob-verdict {{
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 0.75rem;
    font-weight: 500;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-top: 0.5rem;
}}
.verdict-above {{ color: {AMBER}; }}
.verdict-below {{ color: {TEXT_DIM}; }}
.verdict-avg   {{ color: {TEXT_DIM}; }}

/*  Baseline comparison bar  */
.bar-track {{
    position: relative;
    height: 3px;
    background-color: {SURFACE2};
    border-radius: 2px;
    margin: 1.25rem 0 0.35rem;
}}
.bar-fill {{
    position: absolute;
    height: 100%;
    border-radius: 2px;
    background-color: {BORDER};
}}
.bar-marker {{
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background-color: {AMBER};
    border: 2px solid {BG};
}}
.bar-baseline-marker {{
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 2px;
    height: 12px;
    background-color: {TEXT_DIM};
}}
.bar-labels {{
    display: flex;
    justify-content: space-between;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    color: {TEXT_DIM};
    margin-top: 0.1rem;
}}
.bar-label-baseline {{
    position: absolute;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.6rem;
    color: {TEXT_DIM};
    transform: translateX(-50%);
    white-space: nowrap;
    margin-top: 0.5rem;
}}

/*  NL summary  */
.summary-box {{
    background-color: {SURFACE2};
    border-left: 2px solid {AMBER};
    border-radius: 0 4px 4px 0;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: {TEXT_DIM};
    line-height: 1.6;
    margin-top: 0.75rem;
}}
.summary-box strong {{
    color: {TEXT};
    font-weight: 500;
}}

/*  Sidebar metrics  */
.metric-row {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    padding: 0.55rem 0;
    border-bottom: 1px solid {BORDER};
}}
.metric-key {{
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: {TEXT_DIM};
}}
.metric-val {{
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.9rem;
    font-weight: 500;
    color: {TEXT};
}}
.sidebar-note {{
    font-size: 0.72rem;
    color: {TEXT_DIM};
    line-height: 1.55;
    margin-top: 1rem;
    font-weight: 300;
}}

/*  Divider  */
hr {{
    border: none;
    border-top: 1px solid {BORDER} !important;
    margin: 1.25rem 0 !important;
}}
</style>
""", unsafe_allow_html=True)


#  Load artifacts 
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load_json(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        st.error(f"Missing required file: {filename} — ensure it is in the same directory as app.py.")
        st.stop()
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def load_model(filename):
    path = os.path.join(SCRIPT_DIR, filename)
    if not os.path.exists(path):
        st.error(f"Missing required file: {filename} — ensure it is in the same directory as app.py.")
        st.stop()
    b = xgb.Booster()
    b.load_model(path)
    return b

@st.cache_resource
def load_all():
    return (
        load_model("ctr_model.json"),
        load_json("categories.json"),
        load_json("metrics.json"),
    )

model, categories, metrics = load_all()

FEATURE_COLS = metrics["model_feature_cols"]
OVERALL_CTR  = metrics["overall_ctr"]
VAL_AUC      = metrics["val_auc"]
VAL_LOGLOSS  = metrics["val_logloss"]
VAL_ACC      = metrics["val_accuracy"]

#  Country dropdown helpers 
country_options = sorted(categories["Country"])

HIGH_CTR_COUNTRY = "Netherlands"
LOW_CTR_COUNTRY  = "Singapore"

def encode_cat(feature, raw_value):
    return float(categories[feature].index(raw_value))


#  Session state helpers 
MID_COUNTRY = country_options[len(country_options) // 2]

def reset_defaults():
    st.session_state.update({
        "s_gender":   "Female",
        "s_country":  MID_COUNTRY,
        "s_time":     DAILY_TIME_DEFAULT,
        "s_age":      AGE_DEFAULT,
        "s_income":   INCOME_DEFAULT,
        "s_internet": INTERNET_DEFAULT,
        "s_hour":     12,
        "s_day":      "Monday",
        "show_result": False,
    })

def set_high_ctr():
    st.session_state.update({
        "s_gender":   "Female",
        "s_country":  HIGH_CTR_COUNTRY,
        "s_time":     28,
        "s_age":      56,
        "s_income":   18_000,
        "s_internet": 108,
        "s_hour":     20,
        "s_day":      "Saturday",
        "show_result": False,
    })

def set_low_ctr():
    st.session_state.update({
        "s_gender":   "Male",
        "s_country":  LOW_CTR_COUNTRY,
        "s_time":     94,
        "s_age":      24,
        "s_income":   74_000,
        "s_internet": 278,
        "s_hour":     14,
        "s_day":      "Wednesday",
        "show_result": False,
    })

if "show_result" not in st.session_state:
    reset_defaults()


#  Sidebar 
with st.sidebar:
    st.markdown("<div class='eyebrow' style='margin-top:0.5rem'>Model Performance</div>",
                unsafe_allow_html=True)
    st.markdown(f"""
<div class='metric-row'><span class='metric-key'>Validation AUC</span>
<span class='metric-val'>{VAL_AUC:.4f}</span></div>
<div class='metric-row'><span class='metric-key'>Log Loss</span>
<span class='metric-val'>{VAL_LOGLOSS:.4f}</span></div>
<div class='metric-row'><span class='metric-key'>Accuracy</span>
<span class='metric-val'>{VAL_ACC*100:.1f}%</span></div>
<div class='metric-row'><span class='metric-key'>Dataset CTR</span>
<span class='metric-val'>{OVERALL_CTR*100:.1f}%</span></div>
""", unsafe_allow_html=True)

    st.markdown("""
<p class='sidebar-note'>
Trained on a reduced, fully-interpretable feature set.
Near-unique fields such as City and Ad Topic Line were excluded 
they carry no generalizable signal across unseen impressions.
</p>""", unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Feature Set</div>", unsafe_allow_html=True)
    for col in FEATURE_COLS:
        st.markdown(
            f"<div style='font-family:IBM Plex Mono,monospace;font-size:0.72rem;"
            f"color:#7A8499;padding:0.15rem 0'>{col}</div>",
            unsafe_allow_html=True,
        )


#  Page header 
st.markdown("""
<div style='padding: 1.25rem 0 0.75rem;'>
  <div class='page-title'>Will This Ad Get Clicked?</div>
  <div class='page-sub'>XGBoost CTR prediction &nbsp;·&nbsp; Advertising Dataset &nbsp;·&nbsp; 10,000 records</div>
</div>
""", unsafe_allow_html=True)

#  Preset buttons 
c1, c2, c3, _pad = st.columns([1.2, 1.2, 0.9, 4.7])
with c1:
    if st.button("HIGH-CTR EXAMPLE", key="btn_high", width="stretch"):
        set_high_ctr()
with c2:
    if st.button("LOW-CTR EXAMPLE", key="btn_low", width="stretch"):
        set_low_ctr()
with c3:
    if st.button("RESET", key="btn_reset", width="stretch"):
        reset_defaults()

st.markdown("<div style='height:0.25rem'></div>", unsafe_allow_html=True)

#  Input form 
with st.form("prediction_form"):

    #  Row 1: categoricals (short controls) 
    st.markdown("<div class='eyebrow'>User Profile</div>", unsafe_allow_html=True)

    cat_c1, cat_c2, cat_c3 = st.columns([1, 1, 2])

    with cat_c1:
        gender_sel = st.radio(
            "Gender",
            options=["Female", "Male"],
            index=["Female", "Male"].index(st.session_state.get("s_gender", "Female")),
            horizontal=False,
            key="form_gender",
        )

    with cat_c2:
        day_default  = st.session_state.get("s_day", "Monday")
        day_idx      = DAY_NAMES.index(day_default) if day_default in DAY_NAMES else 0
        day_sel      = st.selectbox("Day of Week", options=DAY_NAMES,
                                    index=day_idx, key="form_day")

    with cat_c3:
        country_default_raw = st.session_state.get("s_country", MID_COUNTRY)
        country_idx = (
            country_options.index(country_default_raw)
            if country_default_raw in country_options else 0
        )
        country_sel_display = st.selectbox(
            "Country",
            options=country_options,
            index=country_idx,
            key="form_country",
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Browsing Behaviour</div>", unsafe_allow_html=True)

    # Row 2: numeric sliders 
    sl_c1, sl_c2 = st.columns(2)

    with sl_c1:
        time_sel = st.slider(
            "Daily Time on Site  (minutes)",
            min_value=DAILY_TIME_MIN, max_value=DAILY_TIME_MAX,
            value=st.session_state.get("s_time", DAILY_TIME_DEFAULT),
            step=1, key="form_time",
        )
        income_sel = st.slider(
            "Area Income  ($)",
            min_value=INCOME_MIN, max_value=INCOME_MAX,
            value=st.session_state.get("s_income", INCOME_DEFAULT),
            step=500, format="$%d", key="form_income",
        )

    with sl_c2:
        internet_sel = st.slider(
            "Daily Internet Usage  (minutes)",
            min_value=INTERNET_MIN, max_value=INTERNET_MAX,
            value=st.session_state.get("s_internet", INTERNET_DEFAULT),
            step=5, key="form_internet",
        )
        age_sel = st.slider(
            "Age",
            min_value=AGE_MIN, max_value=AGE_MAX,
            value=st.session_state.get("s_age", AGE_DEFAULT),
            step=1, key="form_age",
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    st.markdown("<div class='eyebrow'>Timing</div>", unsafe_allow_html=True)

    hr_c1, hr_c2 = st.columns([2, 3])
    with hr_c1:
        hour_sel = st.slider(
            "Hour of Day  (0 = midnight)",
            min_value=0, max_value=23,
            value=st.session_state.get("s_hour", 12),
            step=1, key="form_hour",
        )

    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    submitted = st.form_submit_button(
        "RUN PREDICTION",
        width="content",
        type="primary",
    )


#  Inference 
if submitted:
    country_raw  = country_sel_display
    day_of_week  = DAY_NAMES.index(day_sel)

    feature_map  = {
        "Gender":                  encode_cat("Gender", gender_sel),
        "Country":                 encode_cat("Country", country_raw),
        "Daily_Time_Spent_on_Site": float(time_sel),
        "Age":                      float(age_sel),
        "Area_Income":              float(income_sel),
        "Daily_Internet_Usage":     float(internet_sel),
        "hour":                     float(hour_sel),
        "day_of_week":              float(day_of_week),
    }
    display_map  = {
        "Gender":                  gender_sel,
        "Country":                 country_raw,
        "Daily_Time_Spent_on_Site": f"{time_sel} min",
        "Age":                      str(age_sel),
        "Area_Income":              f"${income_sel:,}",
        "Daily_Internet_Usage":     f"{internet_sel} min",
        "hour":                     f"{hour_sel:02d}:00",
        "day_of_week":              day_sel,
    }

    x       = np.array([[feature_map[c] for c in FEATURE_COLS]], dtype=np.float32)
    dm      = xgb.DMatrix(x, feature_names=FEATURE_COLS)
    prob    = float(model.predict(dm)[0])
    contribs = model.predict(dm, pred_contribs=True)[0]

    st.session_state.update({
        "show_result":       True,
        "res_prob":          prob,
        "res_bias":          float(contribs[-1]),
        "res_contribs":      contribs[:-1].tolist(),
        "res_display_map":   display_map,
    })


#  Results 
if st.session_state.get("show_result"):
    prob         = st.session_state["res_prob"]
    bias         = st.session_state["res_bias"]
    contribs_raw = st.session_state["res_contribs"]
    display_map  = st.session_state["res_display_map"]

    st.markdown("<hr>", unsafe_allow_html=True)

    left_col, right_col = st.columns([1, 1.6])

    #  Left: probability + benchmark bar 
    with left_col:
        diff    = prob - OVERALL_CTR
        if diff > 0.05:
            verdict_label = "ABOVE AVERAGE"
            verdict_cls   = "verdict-above"
        elif diff < -0.05:
            verdict_label = "BELOW AVERAGE"
            verdict_cls   = "verdict-below"
        else:
            verdict_label = "NEAR AVERAGE"
            verdict_cls   = "verdict-avg"

        # Percentage bar: 0–100% track, marker at prob, tick at baseline
        pct_prob     = prob * 100
        pct_baseline = OVERALL_CTR * 100
        # marker positions as CSS left %
        pos_prob     = round(min(max(pct_prob, 1), 99), 1)
        pos_base     = round(min(max(pct_baseline, 1), 99), 1)

        st.markdown(f"""
<div class='prob-container'>
  <div class='prob-eyebrow'>Predicted Click Probability</div>
  <div class='prob-number'>{pct_prob:.1f}<span style='font-size:2rem;font-weight:400;color:#7A8499'>%</span></div>
  <div class='prob-verdict {verdict_cls}'>{verdict_label}</div>

  <!-- Benchmark bar -->
  <div style='position:relative; margin-top:1.4rem;'>
    <div style='height:3px; background:{SURFACE2}; border-radius:2px; position:relative;'>
      <!-- baseline tick -->
      <div style='position:absolute; left:{pos_base}%; top:50%;
                  transform:translate(-50%,-50%);
                  width:2px; height:12px; background:{BORDER};'></div>
      <!-- predicted marker -->
      <div style='position:absolute; left:{pos_prob}%; top:50%;
                  transform:translate(-50%,-50%);
                  width:10px; height:10px; border-radius:50%;
                  background:{AMBER}; border:2px solid {BG};'></div>
    </div>
    <!-- end labels -->
    <div style='display:flex; justify-content:space-between;
                font-family:IBM Plex Mono,monospace; font-size:0.62rem;
                color:{TEXT_DIM}; margin-top:0.35rem;'>
      <span>0%</span>
      <span>100%</span>
    </div>
    <!-- baseline label positioned under the tick -->
    <div style='position:relative; height:1rem; margin-top:-0.9rem;'>
      <span style='position:absolute; left:{pos_base}%; transform:translateX(-50%);
                   font-family:IBM Plex Mono,monospace; font-size:0.6rem;
                   color:{TEXT_DIM}; white-space:nowrap;'>
        baseline {pct_baseline:.1f}%
      </span>
    </div>
  </div>

  <div style='margin-top:1.2rem; font-size:0.72rem; color:{TEXT_DIM};
              font-family:IBM Plex Mono,monospace;'>
    delta &nbsp;<span style='color:{"#F5B841" if diff >= 0 else TEXT_DIM}'>{diff*100:+.1f} pp</span>
  </div>
</div>
""", unsafe_allow_html=True)

    #  Right: SHAP bar chart + summary 
    with right_col:
        st.markdown("<div class='eyebrow'>Feature Contributions</div>",
                    unsafe_allow_html=True)

        feat_names   = FEATURE_COLS
        pairs        = sorted(zip(feat_names, contribs_raw),
                              key=lambda t: abs(t[1]), reverse=True)
        bar_labels   = [f"{fn}  ({display_map[fn]})" for fn, _ in pairs]
        bar_values   = [v for _, v in pairs]
        bar_colors   = [POS_COLOR if v >= 0 else NEG_COLOR for v in bar_values]

        fig = go.Figure(go.Bar(
            x=bar_values,
            y=bar_labels,
            orientation="h",
            marker=dict(color=bar_colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>%{x:.4f} log-odds<extra></extra>",
        ))
        fig.update_layout(
            plot_bgcolor  = "rgba(0,0,0,0)",
            paper_bgcolor = "rgba(0,0,0,0)",
            font=dict(family="IBM Plex Sans", color=TEXT_DIM, size=11),
            xaxis=dict(
                title="Contribution (log-odds)",
                gridcolor=BORDER,
                zerolinecolor="#4A5568",
                zerolinewidth=1,
                title_font=dict(size=10, color=TEXT_DIM),
                tickfont=dict(family="IBM Plex Mono", size=10),
            ),
            yaxis=dict(
                gridcolor="rgba(0,0,0,0)",
                automargin=True,
                tickfont=dict(size=10.5),
            ),
            margin=dict(l=10, r=10, t=10, b=40),
            height=290,
            bargap=0.3,
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown(
            f"<div style='font-size:0.67rem; color:{TEXT_DIM}; "
            f"font-family:IBM Plex Mono,monospace; margin-top:-0.5rem; margin-bottom:0.5rem;'>"
            f"base term &nbsp;{bias:.4f} log-odds</div>",
            unsafe_allow_html=True,
        )

        # NL summary
        NICE = {
            "Gender":                  "Gender",
            "Country":                 "Country",
            "Daily_Time_Spent_on_Site": "Daily Time on Site",
            "Age":                      "Age",
            "Area_Income":              "Area Income",
            "Daily_Internet_Usage":     "Daily Internet Usage",
            "hour":                     "Hour of Day",
            "day_of_week":              "Day of Week",
        }
        def dir_word(v):
            return "pushing click probability up" if v >= 0 else "pushing click probability down"
        def dir_short(v):
            return "a smaller positive effect" if v >= 0 else "a smaller negative effect"

        top2 = pairs[:2]
        if len(top2) >= 2:
            fn1, v1 = top2[0]; fn2, v2 = top2[1]
            summary = (f"<strong>{NICE[fn1]}</strong> was the dominant driver, {dir_word(v1)}. "
                       f"<strong>{NICE[fn2]}</strong> had {dir_short(v2)}.")
        elif len(top2) == 1:
            fn1, v1 = top2[0]
            summary = f"<strong>{NICE[fn1]}</strong> was the dominant driver, {dir_word(v1)}."
        else:
            summary = "No dominant feature identified for this prediction."

        st.markdown(f"<div class='summary-box'>{summary}</div>", unsafe_allow_html=True)
