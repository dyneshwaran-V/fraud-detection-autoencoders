import json
import os
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🛡️",
    layout="wide",
)

# Dark theme with distinct gradient sections for visual clarity
st.markdown(
    """
    <style>
    @keyframes fadeInUp {
        from {
            opacity: 0;
            transform: translateY(14px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }
    .stApp {
        background-color: #090d16;
        color: #f8fafc;
    }
    .stMarkdown, .stSubheader, h1, h2, h3, p, label {
        color: #f8fafc !important;
    }
    .block-container {
        padding-top: 3.5rem !important;
    }
    .top-header {
        padding: 0.5rem 0 1.25rem 0;
        border-bottom: 1px solid #1e293b;
        margin-bottom: 1.5rem;
        animation: fadeInUp 0.45s ease-out;
    }
    .top-eyebrow {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: #38bdf8;
        margin-bottom: 0.35rem;
    }
    .top-title {
        margin: 0;
        font-size: 2.35rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #f8fafc !important;
        line-height: 1.15;
    }
    .top-subtitle {
        margin: 0.45rem 0 0 0;
        color: #94a3b8 !important;
        font-size: 1rem;
    }
    .kpi-card {
        padding: 1.2rem 1.3rem;
        border-radius: 12px;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4);
        margin-bottom: 0.75rem;
        border: 1px solid rgba(255, 255, 255, 0.08);
        animation: fadeInUp 0.6s ease-out;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }
    .kpi-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.55);
    }
    .floating-section {
        background: linear-gradient(145deg, #0f172a 0%, #111827 100%);
        padding: 1.25rem 1.35rem;
        border-radius: 14px;
        border: 1px solid rgba(255, 255, 255, 0.09);
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.5);
        animation: fadeInUp 0.7s ease-out;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        margin-bottom: 1rem;
    }
    .floating-section:hover {
        transform: translateY(-4px);
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.65);
    }
    .border-blue { background: linear-gradient(135deg, #0f172a 0%, #0c4a6e 100%); }
    .border-amber { background: linear-gradient(135deg, #1c1917 0%, #78350f 100%); }
    .border-green { background: linear-gradient(135deg, #052e16 0%, #065f46 100%); }
    .border-red { background: linear-gradient(135deg, #1f1218 0%, #881337 100%); }
    .kpi-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #cbd5e1;
        margin-bottom: 0.3rem;
    }
    .kpi-value {
        font-size: 1.9rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.84rem;
        color: #e2e8f0;
        margin-top: 0.3rem;
    }
    .step-card {
        padding: 1.15rem 1.25rem;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.35);
        border: 1px solid rgba(255, 255, 255, 0.08);
        height: 100%;
    }
    .step-title {
        font-weight: 700;
        font-size: 1rem;
        color: #ffffff;
        margin-bottom: 0.35rem;
    }
    .step-desc {
        font-size: 0.9rem;
        color: #cbd5e1 !important;
        margin: 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="top-header">
        <div class="top-eyebrow">Transaction Monitoring · Unsupervised Autoencoder</div>
        <h1 class="top-title">Credit Card Fraud Detection</h1>
        <p class="top-subtitle">
            Identifies unusual card activity by comparing each transaction against normal spending patterns.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

metrics_path = os.path.join("model", "metrics.json")
results_path = os.path.join("model", "test_results.csv")

if not os.path.exists(metrics_path) or not os.path.exists(results_path):
    st.warning(
        "No analysis results found yet. Please run `python train.py` first to generate the report."
    )
    st.stop()

with open(metrics_path, "r") as f:
    metrics = json.load(f)

results_df = pd.read_csv(results_path)

false_alarms = metrics["flagged_transactions"] - metrics["detected_fraud"]
missed_fraud = metrics["actual_fraud"] - metrics["detected_fraud"]

# Big, explainable Executive Summary card
st.markdown(
    f"""
    <div style="
        background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
        padding: 1.5rem 1.8rem;
        border-radius: 14px;
        border: 1px solid rgba(52, 211, 153, 0.35);
        box-shadow: 0 4px 16px rgba(0, 0, 0, 0.4);
        margin-bottom: 1.35rem;
    ">
        <div style="font-size: 0.85rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em; color: #34d399; margin-bottom: 0.45rem;">
            📋 Executive Summary
        </div>
        <div style="font-size: 1.25rem; font-weight: 600; color: #ffffff; line-height: 1.5; margin-bottom: 0.65rem;">
            Out of <span style="color: #38bdf8;">{metrics['total_transactions']:,}</span> transactions reviewed, the system flagged
            <span style="color: #fbbf24;">{metrics['flagged_transactions']:,}</span> as unusual — successfully catching
            <span style="color: #34d399;">{metrics['detected_fraud']} out of {metrics['actual_fraud']}</span> actual fraud cases
            (<span style="color: #34d399;">{metrics['recall'] * 100:.1f}%</span>).
        </div>
        <div style="font-size: 0.95rem; color: #cbd5e1; line-height: 1.55;">
            Because the model only studied normal spending behavior, any transaction that looks unusual receives a high
            <b>Unusualness Score</b>. Transactions scoring above <b>{metrics['threshold']:.2f}</b> are sent for review.
            This catches most fraud automatically while keeping false alarms low ({false_alarms:,} out of {metrics['total_transactions']:,} total transactions).
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Top KPI Cards
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(
        f"""
        <div class="kpi-card border-blue">
            <div class="kpi-label">Transactions Reviewed</div>
            <div class="kpi-value">{metrics['total_transactions']:,}</div>
            <div class="kpi-sub">Total test transactions checked</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
        <div class="kpi-card border-amber">
            <div class="kpi-label">Flagged for Review</div>
            <div class="kpi-value">{metrics['flagged_transactions']:,}</div>
            <div class="kpi-sub">{false_alarms:,} false alarms · {metrics['detected_fraud']} real fraud</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f"""
        <div class="kpi-card border-green">
            <div class="kpi-label">Fraud Caught</div>
            <div class="kpi-value">{metrics['detected_fraud']} / {metrics['actual_fraud']}</div>
            <div class="kpi-sub">{metrics['recall'] * 100:.1f}% Recall · {metrics['precision'] * 100:.1f}% Precision</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:
    st.markdown(
        f"""
        <div class="kpi-card border-red">
            <div class="kpi-label">Alert Cutoff Score</div>
            <div class="kpi-value">{metrics['threshold']:.2f}</div>
            <div class="kpi-sub">F1-Score: {metrics['f1_score']:.4f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Separate Floating Visual Analysis Section (Side-by-Side)
st.divider()
st.subheader("📊 Visual Analysis")
g_left, g_right = st.columns(2)

with g_left:
    st.markdown('<div class="floating-section">', unsafe_allow_html=True)
    st.markdown("**📈 Normal vs. Fraudulent Unusualness Scores**")
    st.caption("Transactions right of the yellow dashed Alert Cutoff line are flagged.")
    fig, ax = plt.subplots(figsize=(6.5, 4), facecolor="#0f172a")
    ax.set_facecolor("#0f172a")

    normal_errors = results_df[results_df["actual_class"] == 0]["reconstruction_error"]
    fraud_errors = results_df[results_df["actual_class"] == 1]["reconstruction_error"]

    x_max = max(metrics["threshold"] * 4, float(fraud_errors.quantile(0.95)))
    bins = 45

    ax.hist(
        normal_errors[normal_errors <= x_max],
        bins=bins,
        alpha=0.65,
        color="#38bdf8",
        edgecolor="#0f172a",
        linewidth=0.6,
        label="Normal Transactions",
        log=True,
    )
    ax.hist(
        fraud_errors[fraud_errors <= x_max],
        bins=bins,
        alpha=0.80,
        color="#fb7185",
        edgecolor="#0f172a",
        linewidth=0.6,
        label="Fraudulent Transactions",
        log=True,
    )
    ax.axvline(
        metrics["threshold"],
        color="#fbbf24",
        linestyle="--",
        linewidth=2.5,
        label=f"Alert Cutoff ({metrics['threshold']:.2f})",
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.set_xlabel("Unusualness Score (MSE)", color="#e2e8f0", fontsize=9.5, labelpad=6)
    ax.set_ylabel("Transactions (log)", color="#e2e8f0", fontsize=9.5, labelpad=6)
    legend = ax.legend(frameon=False, fontsize=9, loc="upper right")
    for text in legend.get_texts():
        text.set_color("#f8fafc")
    ax.grid(axis="y", linestyle=":", alpha=0.3, color="#475569")
    fig.tight_layout()
    st.pyplot(fig)
    st.markdown("</div>", unsafe_allow_html=True)

with g_right:
    st.markdown('<div class="floating-section">', unsafe_allow_html=True)
    st.markdown("**🎯 Alert Outcome Breakdown**")
    st.caption("Summary of confirmed fraud caught, false alarms, and missed fraud.")
    fig2, ax2 = plt.subplots(figsize=(6.5, 4), facecolor="#0f172a")
    ax2.set_facecolor("#0f172a")

    categories = ["Confirmed Fraud\n(Caught)", "False Alarms\n(Normal Flagged)", "Missed Fraud\n(Not Flagged)"]
    counts = [metrics["detected_fraud"], false_alarms, missed_fraud]
    colors = ["#34d399", "#fbbf24", "#fb7185"]

    bars = ax2.barh(categories, counts, color=colors, height=0.5, edgecolor="none")
    ax2.invert_yaxis()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_color("#334155")
    ax2.spines["bottom"].set_color("#334155")
    ax2.tick_params(colors="#cbd5e1", labelsize=9)
    ax2.set_xlabel("Number of Transactions", color="#e2e8f0", fontsize=9.5, labelpad=6)
    ax2.grid(axis="x", linestyle=":", alpha=0.3, color="#475569")

    for bar, count in zip(bars, counts):
        ax2.text(
            bar.get_width() + max(counts) * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,}",
            va="center",
            fontweight="bold",
            fontsize=9.5,
            color="#f8fafc",
        )
    ax2.set_xlim(0, max(counts) * 1.18)
    fig2.tight_layout()
    st.pyplot(fig2)
    st.markdown("</div>", unsafe_allow_html=True)

st.divider()

# Flagged Transactions Table with simple filter
st.subheader("🚩 Flagged Transactions for Review")
flagged_df = results_df[results_df["predicted_anomaly"] == 1].copy()
flagged_df = flagged_df.sort_values(by="reconstruction_error", ascending=False)
flagged_df["Status"] = flagged_df["actual_class"].map({1: "Confirmed Fraud", 0: "False Alarm (Normal)"})

filter_choice = st.radio(
    "Filter flagged transactions:",
    ["All Flagged", "Confirmed Fraud Only", "False Alarms Only"],
    horizontal=True,
)

if filter_choice == "Confirmed Fraud Only":
    filtered_df = flagged_df[flagged_df["actual_class"] == 1]
elif filter_choice == "False Alarms Only":
    filtered_df = flagged_df[flagged_df["actual_class"] == 0]
else:
    filtered_df = flagged_df

display_df = filtered_df[["reconstruction_error", "Status"]].rename(
    columns={"reconstruction_error": "Unusualness Score"}
)
st.write(f"Showing {min(100, len(display_df))} of {len(display_df)} matching transactions (highest score first):")
st.dataframe(display_df.head(100), use_container_width=True)

# Simple 3-step explanation for non-technical readers
st.subheader("💡 How This System Works")
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        """
        <div class="step-card" style="background: linear-gradient(135deg, #0f172a 0%, #0c4a6e 100%);">
            <div class="step-title">1. Learn Normal Patterns</div>
            <p class="step-desc">The AI studies only normal credit card transactions to understand everyday spending behavior.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s2:
    st.markdown(
        """
        <div class="step-card" style="background: linear-gradient(135deg, #1c1917 0%, #78350f 100%);">
            <div class="step-title">2. Score Each Transaction</div>
            <p class="step-desc">Every new transaction gets an Unusualness Score based on how different it looks from normal.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s3:
    st.markdown(
        """
        <div class="step-card" style="background: linear-gradient(135deg, #052e16 0%, #065f46 100%);">
            <div class="step-title">3. Flag Above Cutoff</div>
            <p class="step-desc">Any transaction scoring above the Alert Cutoff is flagged for fraud review.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
