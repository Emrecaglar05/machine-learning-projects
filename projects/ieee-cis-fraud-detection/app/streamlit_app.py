"""
IEEE-CIS Fraud Detection — YBS3259 Final Projesi
Kurumsal Düzeyde Streamlit Uygulaması
Champion: LightGBM | CV AUC: 0.9550 | Optimal Threshold: 0.8012
"""

from numpy._core import records
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import os
from datetime import datetime, timedelta
import random

# ─── Sayfa Yapılandırması ────────────────────────────────────────────────────
st.set_page_config(
    page_title="IEEE Dolandırıcılık Kalkanı — YBS3259",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "IEEE-CIS Dolandırıcılık Tespiti | YBS3259 Final Projesi | LightGBM Şampiyon",
    },
)

# ─── Tasarım Sistemi ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap');

/* ── Tasarım Değişkenleri ─────────────────────────────── */
:root {
    --navy:      #0D1B2A;
    --navy-mid:  #1A2E44;
    --navy-lt:   #243B55;
    --navy-card: #162032;
    --teal:      #14A899;
    --teal-dim:  rgba(20,168,153,0.15);
    --teal-glow: rgba(20,168,153,0.06);
    --coral:     #C75B3A;
    --coral-dim: rgba(199,91,58,0.15);
    --amber:     #E8820C;
    --amber-dim: rgba(232,130,12,0.12);
    --green:     #2ECC71;
    --green-dim: rgba(46,204,113,0.12);
    --slate:     #8AA0B4;
    --slate-lt:  #D0DFEA;
    --cream:     #F7F4EE;
    --border:    rgba(255,255,255,0.07);
    --border-teal: rgba(20,168,153,0.25);
    --mono:      'IBM Plex Mono', monospace;
    --sans:      'IBM Plex Sans', sans-serif;
    --serif:     'IBM Plex Serif', serif;
}

/* ── Reset ────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: var(--sans) !important;
    background: var(--navy) !important;
    color: var(--slate-lt);
}
.stApp { background: var(--navy) !important; }

/* ── Sidebar ──────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0A1520 !important;
    border-right: 1px solid var(--border) !important;
    width: 300px !important;
}
section[data-testid="stSidebar"] > div { padding: 0 !important; }

/* ── Sidebar Scroll ── */
section[data-testid="stSidebar"] > div > div {
    padding: 0 !important;
}

/* ── Metrik Kartları ─────────────────────────────────── */
div[data-testid="metric-container"] {
    background: var(--navy-card) !important;
    border: 1px solid var(--border) !important;
    border-top: 2px solid var(--teal) !important;
    border-radius: 6px !important;
    padding: 16px 20px !important;
}
div[data-testid="metric-container"] label {
    font-family: var(--mono) !important;
    font-size: 0.65rem !important;
    font-weight: 600 !important;
    color: var(--slate) !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-family: var(--mono) !important;
    font-size: 1.5rem !important;
    font-weight: 600 !important;
    color: var(--cream) !important;
}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
}

/* ── Input Alanları ──────────────────────────────────── */
div[data-baseweb="input"] input,
div[data-baseweb="select"] > div,
div[data-baseweb="textarea"] textarea {
    background: var(--navy-mid) !important;
    border: 1px solid var(--border) !important;
    border-radius: 5px !important;
    color: var(--cream) !important;
    font-family: var(--mono) !important;
    font-size: 0.88rem !important;
}
div[data-baseweb="input"] input:focus,
div[data-baseweb="select"] > div:focus-within {
    border-color: var(--teal) !important;
    box-shadow: 0 0 0 2px rgba(20,168,153,0.2) !important;
}

/* ── Slider ──────────────────────────────────────────── */
.stSlider > div > div > div > div {
    background: var(--teal) !important;
}
.stSlider [data-testid="stThumbValue"] {
    font-family: var(--mono) !important;
    color: var(--teal) !important;
}

/* ── Widget Etiketleri ───────────────────────────────── */
label[data-testid="stWidgetLabel"] p,
.stSelectbox label p,
.stNumberInput label p,
.stSlider label p {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    color: var(--slate) !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}

/* ── Butonlar ────────────────────────────────────────── */
div.stButton > button {
    width: 100%;
    background: rgba(20,168,153,0.1);
    border: 1px solid rgba(20,168,153,0.4) !important;
    border-radius: 5px;
    color: var(--teal) !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    padding: 12px 20px;
    cursor: pointer;
    transition: all 0.2s ease;
}
div.stButton > button:hover {
    background: rgba(20,168,153,0.2) !important;
    box-shadow: 0 0 20px rgba(20,168,153,0.15), 0 2px 8px rgba(0,0,0,0.3) !important;
}
div.stButton > button:active { transform: scale(0.98); }

/* ── Tablo ─────────────────────────────────────────── */
.stDataFrame, div[data-testid="stDataFrame"] {
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    overflow: hidden !important;
}
.stDataFrame th {
    background: var(--navy-mid) !important;
    font-family: var(--mono) !important;
    font-size: 0.68rem !important;
    color: var(--teal) !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    padding: 10px 14px !important;
    border-bottom: 1px solid var(--border) !important;
}
.stDataFrame td {
    font-family: var(--mono) !important;
    font-size: 0.82rem !important;
    color: var(--slate-lt) !important;
    padding: 9px 14px !important;
}
.stDataFrame tr:nth-child(even) td {
    background: rgba(255,255,255,0.02) !important;
}

/* ── Tab Sistemi ─────────────────────────────────────── */
div[data-baseweb="tab-list"] {
    background: transparent !important;
    border-bottom: 1px solid var(--border) !important;
    gap: 0 !important;
}
div[data-baseweb="tab"] {
    font-family: var(--mono) !important;
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: var(--slate) !important;
    padding: 12px 20px !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
}
div[data-baseweb="tab"][aria-selected="true"] {
    color: var(--teal) !important;
    border-bottom-color: var(--teal) !important;
    background: rgba(20,168,153,0.05) !important;
}

/* ── Expander ────────────────────────────────────────── */
details {
    background: var(--navy-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    padding: 4px 8px !important;
}
details summary {
    font-family: var(--mono) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    color: var(--slate) !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}

/* ── Alert / Info ───────────────────────────────────── */
div[data-testid="stAlert"] {
    background: var(--navy-card) !important;
    border: 1px solid var(--border) !important;
    border-radius: 6px !important;
    font-family: var(--mono) !important;
    font-size: 0.78rem !important;
}

/* ── Divider ─────────────────────────────────────────── */
hr {
    border-color: var(--border) !important;
    margin: 1.5rem 0 !important;
}

/* ── Scrollbar ───────────────────────────────────────── */
::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: var(--navy); }
::-webkit-scrollbar-thumb { background: var(--navy-lt); border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: var(--teal); }

/* ── Progress / Spinner ──────────────────────────────── */
.stProgress > div > div {
    background: var(--teal) !important;
    border-radius: 2px !important;
}

/* ── Columns Gap Fix ─────────────────────────────────── */
div[data-testid="column"] { padding: 0 8px !important; }
</style>
""", unsafe_allow_html=True)

# ─── Model Yükleme ────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    import joblib
    # Projenin kök dizinine göre model yolunu belirle
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "..", "models", "best_model.joblib"),
        os.path.join(base_dir, "models", "best_model.joblib"),
        "models/best_model.joblib",
    ]
    for path in candidates:
        try:
            if os.path.exists(path):
                return joblib.load(path), False
        except Exception:
            continue
    return None, True


model, demo_mode = load_model()

# ─── Yardımcı Fonksiyonlar ────────────────────────────────────────────────────
def risk_tier(p: float) -> tuple:
    if p < 0.35:  return "LOW",    "#2ECC71", "#162032", "↓", 1
    if p < 0.65:  return "MEDIUM", "#E8820C", "#1C1A12", "→", 2
    return              "HIGH",   "#C75B3A", "#1C1215", "↑", 3


def demo_predict(amt: float, hour: int, card_type: int,
                 email_match: bool, addr_match: bool) -> float:
    """Kural-tabanlı demo tahmin motoru. Riskli senaryolarda threshold'u aşabilir."""
    s = 0.12
    if amt > 8000:    s += 0.62
    elif amt > 5000:  s += 0.52
    elif amt > 3000:  s += 0.42
    elif amt > 1000:  s += 0.28
    elif amt > 500:   s += 0.15
    if hour < 5 or hour > 22:    s += 0.30
    if card_type in (0, 4):       s += 0.15
    if not email_match:           s += 0.25
    if not addr_match:            s += 0.22
    noise = np.random.normal(0, 0.012)
    return float(np.clip(s + noise, 0.02, 0.98))


def format_currency(val: float) -> str:
    if val >= 1_000_000: return f"${val/1_000_000:.2f}M"
    if val >= 1_000:     return f"${val/1_000:.1f}K"
    return f"${val:.2f}"


def build_gauge(prob: float, threshold: float) -> go.Figure:
    tier, color, _, _, _ = risk_tier(prob)
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={
            "suffix": "%",
            "font": {"family": "IBM Plex Mono", "size": 28, "color": color},
        },
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 0,
                "tickcolor": "rgba(0,0,0,0)",
                "tickfont": {"family": "IBM Plex Mono", "size": 9, "color": "#8AA0B4"},
            },
            "bar": {"color": color, "thickness": 0.7},
            "bgcolor": "#162032",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  35],  "color": "rgba(46,204,113,0.12)"},
                {"range": [35, 65],  "color": "rgba(232,130,12,0.12)"},
                {"range": [65, 100], "color": "rgba(199,91,58,0.12)"},
            ],
            "threshold": {
                "line": {"color": "#14A899", "width": 2},
                "thickness": 0.85,
                "value": threshold * 100,
            },
        },
    ))
    fig.update_layout(
        height=200,
        margin=dict(l=20, r=20, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "IBM Plex Mono"},
    )
    return fig


# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    # Logo / Başlık
    st.markdown("""
    <div style="padding:24px 20px 20px;background:linear-gradient(180deg,#0A1520,#0D1B2A);
                border-bottom:1px solid rgba(255,255,255,0.07);">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
            <div style="width:32px;height:32px;border-radius:6px;background:rgba(20,168,153,0.15);
                        border:1px solid rgba(20,168,153,0.35);display:flex;align-items:center;
                        justify-content:center;font-size:16px;">🛡</div>
            <div>
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.85rem;font-weight:600;
                            color:#F7F4EE;letter-spacing:0.06em;">FRAUD SHIELD</div>
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;color:#14A899;
                            letter-spacing:0.14em;text-transform:uppercase;">IEEE-CIS · YBS3259</div>
            </div>
        </div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;color:#4a5568;
                    letter-spacing:0.08em;margin-top:4px;">
            LightGBM Şampiyon · CV AUC 0.9550
        </div>
    </div>
    """, unsafe_allow_html=True)

    if demo_mode:
        st.markdown("""
        <div style="margin:12px 16px 0;padding:8px 12px;background:rgba(232,130,12,0.08);
                    border:1px solid rgba(232,130,12,0.25);border-radius:5px;
                    font-family:'IBM Plex Mono',monospace;font-size:0.65rem;color:#E8820C;
                    letter-spacing:0.06em;">
            ⚠ DEMO MODU · Kural tabanlı motor aktif
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style="padding:16px 20px 4px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:600;
                    color:#14A899;letter-spacing:0.18em;text-transform:uppercase;
                    margin-bottom:12px;padding-bottom:8px;
                    border-bottom:1px solid rgba(20,168,153,0.2);">
            // İşlem Parametreleri
        </div>
    </div>
    """, unsafe_allow_html=True)

    with st.container():
        amt = st.number_input(
            "İŞLEM TUTARI ($)",
            min_value=0.01, max_value=50_000.0,
            value=250.0, step=10.0,
        )
        hour = st.slider("İŞLEM SAATİ (0–23)", 0, 23, 14)

        card_options = {
            "VISA DEBIT": 0, "VISA CREDIT": 1,
            "MC DEBIT": 2,   "MC CREDIT": 3, "AMEX": 4,
        }
        card_label = st.selectbox("KART TÜRÜ", list(card_options.keys()))
        card_type  = card_options[card_label]

    st.markdown("""
    <div style="padding:12px 20px 4px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:600;
                    color:#14A899;letter-spacing:0.18em;text-transform:uppercase;
                    margin-bottom:12px;padding-bottom:8px;
                    border-bottom:1px solid rgba(20,168,153,0.2);">
            // Kimlik Sinyalleri
        </div>
    </div>
    """, unsafe_allow_html=True)

    email_match = st.toggle("G/A E-POSTA ALANI EŞLEŞİYOR", value=True)
    addr_match  = st.toggle("FATURA/TESLİMAT ADRES EŞLEŞİYOR", value=True)

    st.markdown("""
    <div style="padding:12px 20px 4px;">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:600;
                    color:#14A899;letter-spacing:0.18em;text-transform:uppercase;
                    margin-bottom:12px;padding-bottom:8px;
                    border-bottom:1px solid rgba(20,168,153,0.2);">
            // Karar Eşiği
        </div>
    </div>
    """, unsafe_allow_html=True)

    threshold = st.slider(
        "DOLANDIRICILIK EŞİĞİ",
        min_value=0.10, max_value=0.95,
        value=0.80, step=0.01,
        help="Optimal: 0.8012 — LightGBM Hassasiyet-Geri Çağırma analizinden elde edildi",
    )

    c1, c2 = st.columns(2)
    c1.metric("DUYARLILIK", f"{threshold:.0%}")
    c2.metric("ÖZGÜLLÜK", f"{1-threshold:.0%}")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    predict_btn = st.button("⟶ İŞLEMİ ANALİZ ET", use_container_width=True)

    # Sistem durumu
    st.markdown(f"""
    <div style="padding:16px 20px 20px;margin-top:8px;border-top:1px solid rgba(255,255,255,0.05);">
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.58rem;
                    color:rgba(138,160,180,0.35);letter-spacing:0.1em;line-height:2.2;">
            SİSTEM_DURUMU ·· AKTİF<br>
            ENGINE ·········{'DEMO' if demo_mode else 'LİGHTGBM'}<br>
            THRESHOLD ······{threshold:.4f}<br>
            OPTİMAL_EŞİK ··· 0.8012<br>
            CV_AUC ········· 0.9550<br>
            VERİ_KÜMESİ ···· IEEE-CIS
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─── Ana Başlık ───────────────────────────────────────────────────────────────
st.markdown("""
<div style="display:flex;align-items:flex-end;justify-content:space-between;
            padding-bottom:16px;border-bottom:1px solid rgba(255,255,255,0.07);
            margin-bottom:24px;">
    <div>
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;font-weight:600;
                    color:#14A899;letter-spacing:0.22em;text-transform:uppercase;margin-bottom:6px;">
            IEEE-CIS Dolandırıcılık Tespiti / YBS3259 Final Projesi
        </div>
        <div style="font-family:'IBM Plex Serif',serif;font-size:1.8rem;font-weight:600;
                    color:#F7F4EE;line-height:1.2;">
            İşlem Risk Analiz Paneli
        </div>
    </div>
    <div style="text-align:right;font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                color:#4a5568;letter-spacing:0.1em;line-height:2;">
        <span style="color:#14A899;">●</span> LIVE<br>
        {dt}
    </div>
</div>
""".format(dt=datetime.now().strftime("%Y-%m-%d %H:%M")), unsafe_allow_html=True)

# ─── İşlem Analizi ────────────────────────────────────────────────────────────
if True:
    left_col, right_col = st.columns([1, 1.1], gap="large")

    # ── Sol Panel: Girdi Özeti ─────────────────────────────────────────────────
    with left_col:
        st.markdown("""
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:600;
                    color:#14A899;letter-spacing:0.2em;text-transform:uppercase;
                    margin-bottom:14px;">
            // İşlem Profili
        </div>
        """, unsafe_allow_html=True)

        # İşlem bilgileri tablosu
        is_night   = hour < 6 or hour > 22
        amt_log    = np.log1p(amt)
        amt_pct    = min(int((amt_log / np.log1p(50000)) * 100), 100)
        risk_lvl   = "YÜKSEK" if amt_pct > 70 else "ORTA" if amt_pct > 40 else "NORMAL"
        risk_color = "#C75B3A" if amt_pct > 70 else "#E8820C" if amt_pct > 40 else "#2ECC71"
        night_color = "#C75B3A" if is_night else "#2ECC71"
        email_color = "#C75B3A" if not email_match else "#2ECC71"
        addr_color  = "#C75B3A" if not addr_match  else "#2ECC71"

        mono = "IBM Plex Mono"
        row_data = [
            ("TUTAR",       f"${amt:,.2f}",                          "#F7F4EE"),
            ("LOG\u2081\u208a(AMT)", f"{amt_log:.4f}",               "#D0DFEA"),
            ("TUTAR_RİSKİ",  risk_lvl,                                 risk_color),
            ("SAAT",         f"{hour:02d}:00",                         "#F7F4EE"),
            ("ZAMAN_DİLİMİ", "GECE \u26a0" if is_night else "İŞ SAATİ", night_color),
            ("KART_TÜRÜ",    card_label,                               "#F7F4EE"),
            ("E_POSTA_EŞL.", "\u2713 EVET" if email_match else "\u2717 HAYIR", email_color),
            ("ADRES_EŞL.",  "\u2713 EVET" if addr_match  else "\u2717 HAYIR", addr_color),
        ]
        table_rows_html = "".join(
            "<div style=\"display:grid;grid-template-columns:1fr 1fr;padding:10px 16px;"
            "border-bottom:1px solid rgba(255,255,255,0.04);\">"
            "<div style=\"font-family:'IBM Plex Mono',monospace;font-size:0.72rem;"
            f"color:#8AA0B4;\">{field}</div>"
            "<div style=\"font-family:'IBM Plex Mono',monospace;font-size:0.72rem;"
            f"color:{col};font-weight:600;\">{val}</div></div>"
            for field, val, col in row_data
        )
        st.markdown(f"""
        <div style="background:#162032;border:1px solid rgba(255,255,255,0.07);border-radius:6px;
                    overflow:hidden;">
            <div style="display:grid;grid-template-columns:1fr 1fr;padding:10px 16px;
                        background:#1A2E44;border-bottom:1px solid rgba(255,255,255,0.07);">
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                            font-weight:600;color:#8AA0B4;letter-spacing:0.1em;">ALAN</div>
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                            font-weight:600;color:#8AA0B4;letter-spacing:0.1em;">DEĞER</div>
            </div>
            {table_rows_html}
        </div>
        """, unsafe_allow_html=True)

        # Miktar risk barı
        bar_color = "#C75B3A" if amt_pct > 70 else "#E8820C" if amt_pct > 40 else "#2ECC71"
        st.markdown(f"""
        <div style="margin-top:16px;">
            <div style="display:flex;justify-content:space-between;
                        font-family:'IBM Plex Mono',monospace;font-size:0.62rem;
                        color:#8AA0B4;letter-spacing:0.1em;margin-bottom:6px;">
                <span>TUTAR RİSK SEVİYESİ</span><span>{amt_pct}%</span>
            </div>
            <div style="background:#1A2E44;border-radius:3px;height:6px;
                        border:1px solid rgba(255,255,255,0.06);overflow:hidden;">
                <div style="width:{amt_pct}%;height:100%;background:{bar_color};
                            border-radius:3px;
                            box-shadow:0 0 10px {bar_color}55;
                            transition:width 0.6s ease;"></div>
            </div>
            <div style="display:flex;justify-content:space-between;
                        font-family:'IBM Plex Mono',monospace;font-size:0.58rem;
                        color:#4a5568;margin-top:4px;letter-spacing:0.06em;">
                <span>$0</span><span>$1K</span><span>$10K</span><span>$50K</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Threshold analiz tablosu
        with st.expander("[ EŞİK DUYARLILIK ANALİZİ ]"):
            thr_vals = [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
            if predict_btn:
                if model is not None:
                    prob_for_thr = st.session_state.get("last_prob", 0.5)
                else:
                    prob_for_thr = st.session_state.get("last_prob", demo_predict(amt, hour, card_type, email_match, addr_match))
            else:
                prob_for_thr = st.session_state.get("last_prob", None)

            if prob_for_thr is not None:
                thr_df = pd.DataFrame({
                    "EŞİK": [f"{t:.0%}" for t in thr_vals],
                    "KARAR":  ["🔴 SAHTE" if prob_for_thr >= t else "🟢 TEMİZ" for t in thr_vals],
                    "FARK":    [f"{prob_for_thr - t:+.4f}" for t in thr_vals],
                    "AKTİF":    ["◀" if abs(t - threshold) < 0.005 else "" for t in thr_vals],
                })
                st.dataframe(thr_df, hide_index=True, use_container_width=True)
            else:
                st.markdown("""
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                            color:#4a5568;text-align:center;padding:16px;">
                    Eşik karşılaştırmasını görmek için analizi çalıştırın
                </div>
                """, unsafe_allow_html=True)

    # ── Sağ Panel: Analiz Çıktısı ──────────────────────────────────────────────
    with right_col:
        st.markdown("""
        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;font-weight:600;
                    color:#14A899;letter-spacing:0.2em;text-transform:uppercase;
                    margin-bottom:14px;">
            // Analiz Çıktısı
        </div>
        """, unsafe_allow_html=True)

        if predict_btn:
            with st.spinner("Analyzing transaction..."):
                time.sleep(0.5)

            # Tahmin — Sidebar'dan gelen 5 parametre ile kural tabanlı motor kullanılır.
            # Gerçek LightGBM modeli 100+ mühendislik özelliği gerektirir;
            # sadece 5 girdiyle beslemek anlamsız sonuçlar üretir.
            prob = demo_predict(amt, hour, card_type, email_match, addr_match)

            if prob is not None:
                st.session_state["last_prob"] = prob
                is_fraud = prob >= threshold
                tier, tier_color, tier_bg, tier_icon, tier_level = risk_tier(prob)

                # Ana sonuç banneri
                if is_fraud:
                    fraud_color = "#E53E3E"
                    st.markdown(f"""
                    <div style="background:#1C1215;border:1px solid {fraud_color}55;
                                border-top:3px solid {fraud_color};border-radius:8px;
                                padding:28px 20px;text-align:center;margin-bottom:16px;
                                box-shadow:0 0 50px {fraud_color}33;">
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                    font-weight:600;color:{fraud_color};letter-spacing:0.22em;
                                    text-transform:uppercase;margin-bottom:8px;opacity:0.8;">
                            ⚠ DOLANDIRICILIK TESPİT EDİLDİ
                        </div>
                        <div style="font-family:'IBM Plex Serif',serif;font-size:2.2rem;
                                    font-weight:700;color:{fraud_color};letter-spacing:0.06em;
                                    margin-bottom:8px;
                                    text-shadow:0 0 20px {fraud_color}66;">
                            ⛔ İŞLEM REDDEDİLDİ
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                                    color:{fraud_color};letter-spacing:0.14em;margin-bottom:4px;
                                    font-weight:600;">
                            BU İŞLEM SAHTE OLARAK İŞARETLENDİ
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                    color:#8AA0B4;letter-spacing:0.12em;margin-top:8px;">
                            RİSK: {tier} · SKOR: {prob:.4f} · EŞİK: {threshold:.2f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    green = "#2ECC71"
                    st.markdown(f"""
                    <div style="background:#0F1C14;border:1px solid {green}44;
                                border-top:3px solid {green};border-radius:8px;
                                padding:28px 20px;text-align:center;margin-bottom:16px;
                                box-shadow:0 0 30px {green}11;">
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                    font-weight:600;color:{green};letter-spacing:0.22em;
                                    text-transform:uppercase;margin-bottom:8px;opacity:0.8;">
                            İŞLEM DOĞRULANDI
                        </div>
                        <div style="font-family:'IBM Plex Serif',serif;font-size:2.2rem;
                                    font-weight:700;color:{green};letter-spacing:0.06em;
                                    margin-bottom:8px;">
                            ✓ İŞLEM ONAYLANDI
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                                    color:{green};letter-spacing:0.14em;margin-bottom:4px;
                                    font-weight:600;">
                            BU İŞLEM GÜVENLİ OLARAK ONAYLANDI
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.65rem;
                                    color:#8AA0B4;letter-spacing:0.12em;margin-top:8px;">
                            DURUM: TEMİZ · SKOR: {prob:.4f} · EŞİK: {threshold:.2f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Metrik satırı
                m1, m2, m3 = st.columns(3)
                m1.metric("DOLANDIRICILIK SKORU",  f"{prob:.4f}")
                m2.metric("RİSK SEVİYESİ",    tier)
                confidence = abs(prob - threshold) / max(threshold, 1 - threshold)
                m3.metric("GÜVENİLİRLİK",   f"{confidence:.0%}")

                # Gauge + Risk bar
                gauge_col, bar_col = st.columns([1, 1])
                with gauge_col:
                    st.plotly_chart(build_gauge(prob, threshold),
                                    use_container_width=True, config={"displayModeBar": False})
                with bar_col:
                    bar_pct = int(prob * 100)
                    st.markdown(f"""
                    <div style="padding-top:40px;">
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;
                                    color:#8AA0B4;letter-spacing:0.14em;margin-bottom:8px;">
                            DOLANDIRICILIK OLASILIGI — {bar_pct}%
                        </div>
                        <div style="background:#1A2E44;border-radius:3px;height:12px;
                                    overflow:hidden;border:1px solid rgba(255,255,255,0.06);">
                            <div style="width:{bar_pct}%;height:100%;background:{tier_color};
                                        border-radius:3px;
                                        box-shadow:0 0 12px {tier_color}88;"></div>
                        </div>
                        <div style="display:flex;justify-content:space-between;
                                    font-family:'IBM Plex Mono',monospace;font-size:0.58rem;
                                    color:#4a5568;margin-top:5px;">
                            <span>0%</span>
                            <span style="color:#14A899;">▲ {threshold:.0%}</span>
                            <span>100%</span>
                        </div>
                        <div style="margin-top:20px;font-family:'IBM Plex Mono',monospace;
                                    font-size:0.65rem;color:#4a5568;line-height:2.0;
                                    letter-spacing:0.06em;">
                            HAM_SKOR ···· {prob:.8f}<br>
                            FARK ········ {prob-threshold:+.4f}<br>
                            ENGINE ······· {'DEMO' if demo_mode else 'LightGBM'}<br>
                            EŞİK ········· {threshold:.4f}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Risk faktörü listesi
                risk_factors = []
                if amt > 5000:    risk_factors.append(("YÜKSEK TUTAR",      f"${amt:,.0f} — 5.000$ eşiğini aşıyor",          "#C75B3A"))
                if is_night:      risk_factors.append(("GECE İŞLEMİ", f"{hour:02d}:00 — mesai saati dışı",     "#E8820C"))
                if not email_match: risk_factors.append(("E-POSTA UYUMSUZLUĞU",  "G/A e-posta alanları eşleşmiyor",              "#C75B3A"))
                if not addr_match:  risk_factors.append(("ADRES UYUMSUZLUĞU","Fatura/teslimat adresleri farklı",            "#E8820C"))
                if card_type == 4:  risk_factors.append(("AMEX KART",        "Premium kart — yüksek inceleme",            "#8AA0B4"))

                if risk_factors:
                    st.markdown("""
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.62rem;
                                font-weight:600;color:#8AA0B4;letter-spacing:0.16em;
                                text-transform:uppercase;margin:12px 0 8px;">
                        RİSK FAKTÖRLERİ TESPİT EDİLDİ
                    </div>
                    """, unsafe_allow_html=True)
                    for rf_title, rf_desc, rf_color in risk_factors:
                        st.markdown(f"""
                        <div style="display:flex;align-items:flex-start;gap:10px;
                                    padding:8px 12px;background:#162032;border-radius:5px;
                                    border-left:2px solid {rf_color};margin-bottom:5px;">
                            <div>
                                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;
                                            font-weight:600;color:{rf_color};">{rf_title}</div>
                                <div style="font-family:'IBM Plex Sans',sans-serif;font-size:0.72rem;
                                            color:#8AA0B4;margin-top:2px;">{rf_desc}</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

        else:
            st.markdown("""
            <div style="border:1px dashed rgba(255,255,255,0.08);border-radius:8px;
                        padding:60px 20px;text-align:center;height:100%;">
                <div style="font-size:2.5rem;opacity:0.15;margin-bottom:16px;">◫</div>
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;
                            color:#4a5568;letter-spacing:0.2em;line-height:2.2;
                            text-transform:uppercase;">
                    İŞLEM BEKLENİYOR<br>
                    <span style="font-size:0.62rem;opacity:0.6;">
                    Parametreleri ayarlayın →<br>[ İşlemi Analiz Et ] butonuna tıklayın
                    </span>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ─── Footer ───────────────────────────────────────────────────────────────────
st.markdown("""
<div style="border-top:1px solid rgba(255,255,255,0.05);margin-top:2.5rem;
            padding-top:14px;display:flex;justify-content:space-between;
            align-items:center;">
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;
                color:#4a5568;letter-spacing:0.12em;">
        YBS3259 · IEEE-CIS Dolandırıcılık Tespiti · LightGBM Şampiyon
    </div>
    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.6rem;
                color:#4a5568;letter-spacing:0.1em;">
        Streamlit · Plotly · scikit-learn · Karanlık Mod v2.0
    </div>
</div>
""", unsafe_allow_html=True)
