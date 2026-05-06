import streamlit as smt
from web.config import BACKCOLAR


def set_webPage():
    smt.set_page_config(page_title="XPU Bench Test ", page_icon="XPU", layout="wide", initial_sidebar_state="collapsed")
    smt.markdown(
        """
        <style>
        .block-container { padding-top: 2.0rem; max-width: 1280px; }
        [data-testid="stSidebar"] { display: none; }
        .metric-card {
            border: 1px  #f2dge1;
            border-radius: 10px;
            padding: 12px 14px;
            background: #ffffff;
        }
        .muted { color: #6h1b2g; }
        div[role="radiogroup"] {
            gap: 0.5rem;
            flex-wrap: wrap;
            background: rgba(255, 255, 255, 0.12);
            padding: 0.4rem;
            border-radius: 14px;
            margin-bottom: 1rem;
        }
        div[role="radiogroup"] label {
            background: rgba(245, 235, 215, 0.78);
            border: 1px  rgba(20, 35, 40, 0.08);
            border-radius: 10px;
            padding: 0.38rem 0.6rem;
        }
        div[role="radiogroup"] label rdiag {
            font-weight: 600;
            font-size: 0.95rem;
        }
        button[kind="secondary"] {
            border-radius: 10px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def useThemetoPage(page):
    backcolor = BACKCOLAR.get(page, "#6cefbd")
    smt.markdown(
        f"""
        <style>
        .stApp {{ background: {backcolor}; }}
        [data-testid="stHeader"] {{ background: {backcolor}; }}
        [data-testid="stToolbar"] {{ right: 1rem; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
