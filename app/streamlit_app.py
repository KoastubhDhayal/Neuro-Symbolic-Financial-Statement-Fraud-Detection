"""Streamlit dashboard for the neuro-symbolic fraud detection project."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import APP_TITLE, OUTPUTS_DIR

st.set_page_config(
    page_title=APP_TITLE,
    page_icon="FD",
    layout="wide",
    initial_sidebar_state="expanded",
)


ACCENT = "#C96C2B"
DEEP = "#11243D"
MUTED = "#E9E1D3"
SOFT = "#3C7A89"
ALERT = "#B93A32"


def inject_styles() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Source+Sans+3:wght@400;600;700&display=swap');
        :root {{
            --bg: #f4efe7;
            --panel: rgba(255,255,255,0.82);
            --text: {DEEP};
            --muted: #5f6c7a;
            --accent: {ACCENT};
            --soft: {SOFT};
            --alert: {ALERT};
            --border: rgba(17,36,61,0.08);
        }}
        .stApp {{
            background:
                radial-gradient(circle at top left, rgba(201,108,43,0.12), transparent 28%),
                radial-gradient(circle at top right, rgba(60,122,137,0.14), transparent 24%),
                linear-gradient(160deg, #f8f2ea 0%, var(--bg) 48%, #ece4d6 100%);
            color: var(--text);
        }}
        .block-container {{
            padding-top: 2rem;
            padding-bottom: 2rem;
        }}
        h1, h2, h3 {{
            font-family: 'Space Grotesk', sans-serif;
            color: var(--text);
            letter-spacing: -0.03em;
        }}
        p, li, label, [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            font-family: 'Source Sans 3', sans-serif;
        }}
        [data-testid="stSidebar"] {{
            background: rgba(17,36,61,0.95);
        }}
        [data-testid="stSidebar"] * {{
            color: #f9f5ee;
        }}
        .hero-card {{
            background: linear-gradient(135deg, rgba(17,36,61,0.96), rgba(32,63,92,0.93));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 24px;
            padding: 1.6rem 1.8rem;
            color: #f9f5ee;
            box-shadow: 0 20px 60px rgba(17,36,61,0.18);
            margin-bottom: 1rem;
        }}
        .hero-kicker {{
            text-transform: uppercase;
            letter-spacing: 0.18em;
            font-size: 0.78rem;
            opacity: 0.72;
        }}
        .hero-title {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2.4rem;
            line-height: 1;
            margin: 0.4rem 0 0.8rem 0;
        }}
        .hero-copy {{
            max-width: 52rem;
            font-size: 1.03rem;
            line-height: 1.5;
            opacity: 0.88;
        }}
        .insight-card {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.1rem;
            min-height: 135px;
            box-shadow: 0 12px 30px rgba(17,36,61,0.07);
        }}
        .insight-label {{
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--muted);
        }}
        .insight-value {{
            font-family: 'Space Grotesk', sans-serif;
            font-size: 2rem;
            margin-top: 0.35rem;
            color: var(--text);
        }}
        .insight-copy {{
            margin-top: 0.35rem;
            color: var(--muted);
            font-size: 0.98rem;
            line-height: 1.35;
        }}
        .section-note {{
            color: var(--muted);
            font-size: 1rem;
            margin-top: -0.25rem;
            margin-bottom: 0.75rem;
        }}
        .record-card {{
            background: rgba(255,255,255,0.9);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            box-shadow: 0 8px 22px rgba(17,36,61,0.06);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data(show_spinner=False)
def load_results() -> tuple[pd.DataFrame, dict]:
    results_path = OUTPUTS_DIR / "pipeline_results.csv"
    summary_path = OUTPUTS_DIR / "pipeline_summary.json"

    if not results_path.exists():
        raise FileNotFoundError(
            f"Missing results file at {results_path}. Run `python -m src.pipeline` first."
        )

    df = pd.read_csv(results_path)
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    numeric_cols = [
        "gvkey",
        "fyear",
        "true_label",
        "anomaly_score",
        "risk_score",
        "predicted_anomaly",
        "beneish_m_score",
        "dechow_f_score_proxy",
        "symbolic_risk_score",
        "symbolic_fraud_flag",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["fyear"] = df["fyear"].astype("Int64")
    df["gvkey"] = df["gvkey"].astype("Int64")
    df["grounding_tier"] = df["grounding_tier"].fillna("unknown")
    df["predicted_anomaly"] = df["predicted_anomaly"].fillna(0).astype(int)
    df["symbolic_fraud_flag"] = df["symbolic_fraud_flag"].fillna(False).astype(bool)
    df["true_label"] = df["true_label"].fillna(0).astype(int)
    df["case_state"] = df.apply(classify_case_state, axis=1)
    df["investigation_priority"] = df.apply(priority_label, axis=1)
    return df, summary


def classify_case_state(row: pd.Series) -> str:
    if row["predicted_anomaly"] and row["symbolic_fraud_flag"]:
        return "Neural + symbolic consensus"
    if row["predicted_anomaly"]:
        return "Neural-only anomaly"
    if row["symbolic_fraud_flag"]:
        return "Symbolic-only concern"
    return "Low concern"


def priority_label(row: pd.Series) -> str:
    if row["grounding_tier"] == "hard" or row["case_state"] == "Neural + symbolic consensus":
        return "Immediate review"
    if row["grounding_tier"] == "soft" or row["symbolic_fraud_flag"]:
        return "Watchlist"
    return "Routine"


def hero(summary: dict, df: pd.DataFrame) -> None:
    positive_rate = (df["predicted_anomaly"].mean() * 100) if len(df) else 0.0
    consensus_rate = (
        ((df["predicted_anomaly"] == 1) & (df["symbolic_fraud_flag"])).mean() * 100
        if len(df)
        else 0.0
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <div class="hero-kicker">Capstone Dashboard</div>
            <div class="hero-title">Neuro-Symbolic Fraud Monitor</div>
            <div class="hero-copy">
                Audit the model as a workflow, not a black box. This dashboard fuses neural anomaly
                detection, confidence grounding, and symbolic reasoning into one analyst-facing surface.
                The current snapshot covers <strong>{summary.get('num_test_samples', len(df)):,}</strong> test windows,
                with <strong>{positive_rate:.1f}%</strong> flagged by the autoencoder and
                <strong>{consensus_rate:.1f}%</strong> landing in neural-symbolic consensus.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metrics(df: pd.DataFrame, summary: dict) -> None:
    positive_count = int(df["predicted_anomaly"].sum())
    symbolic_count = int(df["symbolic_fraud_flag"].sum())
    consensus_count = int(((df["predicted_anomaly"] == 1) & (df["symbolic_fraud_flag"])).sum())
    mean_risk = float(df["risk_score"].mean()) if len(df) else 0.0
    threshold = float(summary.get("threshold", 0.0))

    cards = [
        ("Flagged Windows", f"{positive_count:,}", "Neural anomaly hits across the filtered population."),
        ("Symbolic Flags", f"{symbolic_count:,}", "Cases where rule-based financial red flags crossed the cutoff."),
        ("Consensus Cases", f"{consensus_count:,}", "Highest-confidence windows where both layers align."),
        ("Avg Neural Risk", f"{mean_risk:.3f}", f"Current average risk score. Threshold learned at {threshold:.4f}."),
    ]

    cols = st.columns(4)
    for col, (label, value, copy) in zip(cols, cards):
        col.markdown(
            f"""
            <div class="insight-card">
                <div class="insight-label">{label}</div>
                <div class="insight-value">{value}</div>
                <div class="insight-copy">{copy}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.title("Explore")
    years = sorted(df["fyear"].dropna().astype(int).unique().tolist())
    min_year, max_year = min(years), max(years)
    year_range = st.sidebar.slider("Fiscal year range", min_year, max_year, (min_year, max_year))
    tiers = st.sidebar.multiselect(
        "Grounding tiers",
        options=sorted(df["grounding_tier"].dropna().unique().tolist()),
        default=sorted(df["grounding_tier"].dropna().unique().tolist()),
    )
    case_states = st.sidebar.multiselect(
        "Case states",
        options=sorted(df["case_state"].unique().tolist()),
        default=sorted(df["case_state"].unique().tolist()),
    )
    priority = st.sidebar.multiselect(
        "Priority bands",
        options=["Immediate review", "Watchlist", "Routine"],
        default=["Immediate review", "Watchlist", "Routine"],
    )
    min_risk = st.sidebar.slider("Minimum neural risk", 0.0, 1.0, 0.0, 0.01)
    sample_search = st.sidebar.text_input("Company or sample search", placeholder="e.g. 62100 or 62100_2001")

    filtered = df[
        df["fyear"].between(year_range[0], year_range[1], inclusive="both")
        & df["grounding_tier"].isin(tiers)
        & df["case_state"].isin(case_states)
        & df["investigation_priority"].isin(priority)
        & (df["risk_score"] >= min_risk)
    ].copy()

    if sample_search.strip():
        token = sample_search.strip().lower()
        filtered = filtered[
            filtered["sample_id"].astype(str).str.lower().str.contains(token)
            | filtered["gvkey"].astype(str).str.lower().str.contains(token)
        ]

    st.sidebar.caption(f"{len(filtered):,} rows after filtering")
    return filtered


def render_distribution_section(df: pd.DataFrame) -> None:
    st.subheader("Risk Landscape")
    st.markdown('<div class="section-note">See where anomaly confidence and symbolic pressure reinforce each other.</div>', unsafe_allow_html=True)

    left, right = st.columns((1.2, 1))
    with left:
        scatter = px.scatter(
            df,
            x="risk_score",
            y="symbolic_risk_score",
            color="case_state",
            size="dechow_f_score_proxy",
            hover_name="sample_id",
            hover_data={"gvkey": True, "fyear": True, "beneish_m_score": ":.2f"},
            color_discrete_map={
                "Neural + symbolic consensus": ALERT,
                "Neural-only anomaly": ACCENT,
                "Symbolic-only concern": SOFT,
                "Low concern": "#B7B1A7",
            },
        )
        scatter.update_layout(
            height=430,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.5)",
        )
        st.plotly_chart(scatter, use_container_width=True)

    with right:
        tier_counts = df["grounding_tier"].value_counts().rename_axis("tier").reset_index(name="count")
        tier_chart = px.bar(
            tier_counts,
            x="tier",
            y="count",
            color="tier",
            color_discrete_map={"hard": ALERT, "soft": ACCENT, "normal": SOFT, "unknown": "#B7B1A7"},
        )
        tier_chart.update_layout(
            height=430,
            showlegend=False,
            margin=dict(l=10, r=10, t=10, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(255,255,255,0.5)",
        )
        st.plotly_chart(tier_chart, use_container_width=True)


def render_trend_section(df: pd.DataFrame) -> None:
    st.subheader("Yearly Drift")
    st.markdown('<div class="section-note">Watch how flagged activity moves across fiscal years.</div>', unsafe_allow_html=True)

    trend = (
        df.groupby("fyear", dropna=False)
        .agg(
            mean_risk=("risk_score", "mean"),
            anomaly_rate=("predicted_anomaly", "mean"),
            symbolic_rate=("symbolic_fraud_flag", "mean"),
            cases=("sample_id", "count"),
        )
        .reset_index()
        .sort_values("fyear")
    )
    trend["anomaly_rate"] *= 100
    trend["symbolic_rate"] *= 100

    chart = px.line(
        trend,
        x="fyear",
        y=["anomaly_rate", "symbolic_rate"],
        markers=True,
        color_discrete_sequence=[ACCENT, ALERT],
    )
    chart.update_layout(
        height=370,
        legend_title_text="Rate",
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.5)",
    )
    chart.update_yaxes(title="Rate (%)")
    st.plotly_chart(chart, use_container_width=True)


def render_feature_section(df: pd.DataFrame) -> None:
    st.subheader("Reconstruction Pressure")
    st.markdown('<div class="section-note">Which engineered signals most often surface in top reconstruction errors.</div>', unsafe_allow_html=True)

    exploded = (
        df.assign(feature=df["top_reconstruction_features"].fillna("").str.split(", "))
        .explode("feature")
        .query("feature != ''")
    )
    feature_counts = exploded["feature"].value_counts().reset_index()
    feature_counts.columns = ["feature", "count"]

    feature_chart = px.bar(
        feature_counts.head(10),
        x="count",
        y="feature",
        orientation="h",
        color="count",
        color_continuous_scale=["#EFD6B0", ACCENT, ALERT],
    )
    feature_chart.update_layout(
        height=360,
        coloraxis_showscale=False,
        yaxis=dict(categoryorder="total ascending"),
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.5)",
    )
    st.plotly_chart(feature_chart, use_container_width=True)


def render_casework(df: pd.DataFrame) -> None:
    st.subheader("Casework Bench")
    st.markdown('<div class="section-note">Inspect high-priority windows and their symbolic narratives.</div>', unsafe_allow_html=True)

    ranked = df.sort_values(
        ["investigation_priority", "risk_score", "symbolic_risk_score"],
        ascending=[True, False, False],
    ).reset_index(drop=True)

    left, right = st.columns((1.25, 1))
    with left:
        st.dataframe(
            ranked[
                [
                    "sample_id",
                    "gvkey",
                    "fyear",
                    "investigation_priority",
                    "grounding_tier",
                    "risk_score",
                    "symbolic_risk_score",
                    "case_state",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=430,
        )

    with right:
        if ranked.empty:
            st.info("No cases match the current filters.")
            return

        selected_id = st.selectbox("Inspect a case", ranked["sample_id"].tolist(), index=0)
        row = ranked.loc[ranked["sample_id"] == selected_id].iloc[0]
        st.markdown(
            f"""
            <div class="record-card">
                <h3 style="margin-top:0;">{row['sample_id']}</h3>
                <p><strong>Company:</strong> {int(row['gvkey'])} &nbsp; <strong>Fiscal year:</strong> {int(row['fyear'])}</p>
                <p><strong>Priority:</strong> {row['investigation_priority']} &nbsp; <strong>State:</strong> {row['case_state']}</p>
                <p><strong>Neural risk:</strong> {row['risk_score']:.3f} &nbsp; <strong>Symbolic risk:</strong> {row['symbolic_risk_score']:.3f}</p>
                <p><strong>Grounding tier:</strong> {row['grounding_tier']} &nbsp; <strong>Beneish M-Score:</strong> {row['beneish_m_score']:.2f}</p>
                <p><strong>Top reconstruction features:</strong> {row['top_reconstruction_features']}</p>
                <p><strong>Reason trail:</strong> {row['symbolic_reasons']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.download_button(
            "Download filtered cases",
            data=ranked.to_csv(index=False).encode("utf-8"),
            file_name="filtered_fraud_cases.csv",
            mime="text/csv",
            use_container_width=True,
        )


def main() -> None:
    inject_styles()
    st.title("")
    try:
        df, summary = load_results()
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.code("python -m src.pipeline")
        return

    filtered = sidebar_filters(df)
    hero(summary, filtered)
    render_metrics(filtered, summary)
    st.markdown("")
    render_distribution_section(filtered)
    render_trend_section(filtered)
    render_feature_section(filtered)
    render_casework(filtered)


if __name__ == "__main__":
    main()
