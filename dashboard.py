"""
Streamlit Dashboard for TaskSchedulingDQN
Run with: streamlit run dashboard.py
"""

import streamlit as st
import json
import os
import numpy as np
import pandas as pd
from PIL import Image

# ─────────────────────────────────────────────
# Page config  (must be FIRST streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="TaskSchedulingDQN Dashboard",
    page_icon="⚡",
    layout="wide"
)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
RESULTS_DIR = "results"
TASK_SIZES  = [50, 100, 200, 500, 1000]

# ─────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────
def load_experiment(task_size: int):
    path = os.path.join(RESULTS_DIR, f"tasks_{task_size}", "experiment_details.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def load_rewards(task_size: int):
    path = os.path.join(RESULTS_DIR, f"tasks_{task_size}", f"rewards_data_{task_size}_tasks.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None

def load_image(path: str):
    if os.path.exists(path):
        return Image.open(path)
    return None

def available_sizes():
    return [t for t in TASK_SIZES if load_experiment(t) is not None]

# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
st.sidebar.title("⚡ TaskSchedulingDQN")
st.sidebar.markdown("Energy-Aware Cloud Scheduling with Deep Q-Learning")
st.sidebar.markdown("---")

sizes = available_sizes()
if not sizes:
    st.error("No results found. Run `python main.py` first to generate results.")
    st.stop()

selected_size = st.sidebar.selectbox("Select Task Size", sizes, index=0)
st.sidebar.markdown("---")
st.sidebar.markdown("**Navigation**")
page = st.sidebar.radio(
    "Go to",
    ["📊 Overview", "📈 Learning Curves", "⚡ Energy Analysis",
     "🔬 Episode Deep Dive", "🏆 Algorithm Comparison"]
)

# ─────────────────────────────────────────────
# Load data for selected size
# ─────────────────────────────────────────────
data         = load_experiment(selected_size)
rewards      = load_rewards(selected_size)
episodes_data = data.get("episodes", []) if data else []
num_episodes  = len(episodes_data)

# ─────────────────────────────────────────────
# PAGE: Overview
# ─────────────────────────────────────────────
if page == "📊 Overview":
    st.title("📊 Experiment Overview")
    st.markdown(f"### Task Size: **{selected_size} tasks** | Episodes: **{num_episodes}**")

    if not data or not episodes_data:
        st.warning("No data available for this task size.")
        st.stop()

    ep1     = episodes_data[0]["final_metrics"]
    ep_last = episodes_data[-1]["final_metrics"]

    # KPI cards
    st.markdown("#### Final Episode Metrics")
    c1, c2, c3, c4 = st.columns(4)

    power_delta = ep_last.get("power_consumption", 0) - ep1.get("power_consumption", 0)
    c1.metric("⚡ Power (W)",
              f"{ep_last.get('power_consumption', 0):.2f}",
              delta=f"{power_delta:.2f} W",
              delta_color="inverse")   # red if positive (worse), green if negative (better)
    c2.metric("🖥️ CPU Util (%)",
              f"{ep_last.get('cpu_utilization', 0):.2f}")
    c3.metric("🧠 Memory Util (%)",
              f"{ep_last.get('memory_utilization', 0):.2f}")
    c4.metric("⏱️ Response Time (s)",
              f"{ep_last.get('response_time', 0):.3f}")

    st.markdown("---")

    # Episode progression table
    st.markdown("#### Episode-by-Episode Progression")
    rows = []
    for ep in episodes_data:
        m = ep["final_metrics"]
        rows.append({
            "Episode":         ep["episode"],
            "Power (W)":       round(m.get("power_consumption", 0), 2),
            "CPU Util (%)":    round(m.get("cpu_utilization", 0), 2),
            "Memory Util (%)": round(m.get("memory_utilization", 0), 2),
            "Response Time":   round(m.get("response_time", 0), 3),
            "Latency (ms)":    round(m.get("latency", 0), 2),
            "Error Rate":      round(m.get("error_rate", 0), 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Improvement summary
    if len(episodes_data) >= 2:
        st.markdown("#### Improvement: Episode 1 → Final Episode")
        metrics_to_show = [
            ("power_consumption",  "Power (W)",          True),
            ("cpu_utilization",    "CPU Util (%)",        True),
            ("memory_utilization", "Memory Util (%)",     True),
            ("response_time",      "Response Time (s)",   True),
            ("latency",            "Latency (ms)",        True),
        ]
        imp_rows = []
        for key, label, lower_better in metrics_to_show:
            v1 = ep1.get(key, 0)
            vn = ep_last.get(key, 0)
            if v1 != 0:
                pct = (vn - v1) / abs(v1) * 100
                imp_rows.append({
                    "Metric":         label,
                    "Episode 1":      round(v1, 3),
                    "Final Episode":  round(vn, 3),
                    "Change (%)":     round(pct, 2),
                    "Better?":        "✅" if (pct < 0) == lower_better else "❌"
                })
        st.dataframe(pd.DataFrame(imp_rows), use_container_width=True)

# ─────────────────────────────────────────────
# PAGE: Learning Curves
# ─────────────────────────────────────────────
elif page == "📈 Learning Curves":
    st.title("📈 Learning Curves")

    col1, col2 = st.columns(2)
    with col1:
        img = load_image(os.path.join(RESULTS_DIR, f"tasks_{selected_size}",
                                      f"normalized_rewards_plot_{selected_size}_tasks.png"))
        if img:
            st.image(img, caption="Normalized Rewards", use_container_width=True)
        else:
            st.info("Normalized rewards plot not found. Run main.py first.")

    with col2:
        img = load_image(os.path.join(RESULTS_DIR, f"tasks_{selected_size}",
                                      f"original_rewards_plot_{selected_size}_tasks.png"))
        if img:
            st.image(img, caption="Original Rewards", use_container_width=True)
        else:
            st.info("Original rewards plot not found. Run main.py first.")

    # Interactive reward chart from JSON
    if rewards:
        st.markdown("#### Interactive Reward Chart")
        orig = rewards.get("original", {})
        r1   = orig.get("R1", [])
        r2   = orig.get("R2", [])
        r    = orig.get("R",  [])
        time_pts = orig.get("time", list(range(len(r1))))

        if r1:
            reward_df = pd.DataFrame({
                "Time":         time_pts,
                "R1 (Stage 1)": r1,
                "R2 (Stage 2)": r2,
                "R (Combined)": r
            })
            st.line_chart(reward_df.set_index("Time"), use_container_width=True)
    else:
        st.info("Rewards data not found. Run main.py first.")

    # Power consumption per episode
    if episodes_data:
        st.markdown("#### Power Consumption per Episode")
        ep_nums   = [e["episode"] for e in episodes_data]
        ep_powers = [e["final_metrics"].get("power_consumption", 0) for e in episodes_data]
        power_df  = pd.DataFrame({"Episode": ep_nums, "Power (W)": ep_powers})
        st.line_chart(power_df.set_index("Episode"), use_container_width=True)

        # CPU and Memory per episode
        st.markdown("#### CPU & Memory Utilization per Episode")
        ep_cpu = [e["final_metrics"].get("cpu_utilization", 0) for e in episodes_data]
        ep_mem = [e["final_metrics"].get("memory_utilization", 0) for e in episodes_data]
        util_df = pd.DataFrame({
            "Episode":         ep_nums,
            "CPU Util (%)":    ep_cpu,
            "Memory Util (%)": ep_mem
        })
        st.line_chart(util_df.set_index("Episode"), use_container_width=True)

# ─────────────────────────────────────────────
# PAGE: Energy Analysis
# ─────────────────────────────────────────────
elif page == "⚡ Energy Analysis":
    st.title("⚡ Energy Analysis")

    col1, col2 = st.columns(2)
    with col1:
        img = load_image(os.path.join(RESULTS_DIR, f"tasks_{selected_size}", "energy_vs_time.png"))
        if img:
            st.image(img, caption="Energy vs Time", use_container_width=True)
        else:
            st.info("Energy vs time plot not found. Run main.py first.")

    with col2:
        img = load_image(os.path.join(RESULTS_DIR, f"tasks_{selected_size}", "energy_vs_completion.png"))
        if img:
            st.image(img, caption="Energy vs Task Completion", use_container_width=True)
        else:
            st.info("Energy vs completion plot not found. Run main.py first.")

    # Cross-task-size energy comparison
    st.markdown("#### Energy Comparison Across Task Sizes")
    csv_path = os.path.join(RESULTS_DIR, "energy_consumption_comparison.csv")
    if os.path.exists(csv_path):
        df_cmp = pd.read_csv(csv_path)
        st.dataframe(df_cmp, use_container_width=True)

        plot_cols = [c for c in ["Our_Algorithm", "FCFS", "EDF", "RR", "MOABCQ"]
                     if c in df_cmp.columns]
        if plot_cols and "Number_of_Tasks" in df_cmp.columns:
            st.markdown("#### Energy (W) vs Number of Tasks")
            chart_df = df_cmp.set_index("Number_of_Tasks")[plot_cols]
            st.line_chart(chart_df, use_container_width=True)

        img = load_image(os.path.join(RESULTS_DIR, "energy_consumption_comparison.png"))
        if img:
            st.image(img, caption="Energy Consumption Comparison", use_container_width=True)
    else:
        st.info("Run the full experiment (all task sizes) to see cross-size comparison.")

# ─────────────────────────────────────────────
# PAGE: Episode Deep Dive
# ─────────────────────────────────────────────
elif page == "🔬 Episode Deep Dive":
    st.title("🔬 Episode Deep Dive")

    if not episodes_data:
        st.warning("No episode data available. Run main.py first.")
        st.stop()

    ep_num = st.slider("Select Episode", 1, num_episodes, 1)
    ep     = episodes_data[ep_num - 1]

    st.markdown(f"### Episode {ep_num} — Metrics")
    fm = ep["final_metrics"]
    am = ep.get("avg_metrics", {})

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Final (end of episode)**")
        final_rows = [{"Metric": k, "Value": round(v, 4)} for k, v in fm.items()]
        st.dataframe(pd.DataFrame(final_rows), use_container_width=True)

    with col2:
        st.markdown("**Average (across episode)**")
        avg_rows = [{"Metric": k, "Value": round(v, 4)} for k, v in am.items()]
        st.dataframe(pd.DataFrame(avg_rows), use_container_width=True)

    # Key metrics across all episodes with selected episode highlighted
    st.markdown("#### Key Metrics Across All Episodes")
    key_metrics = [
        ("power_consumption",  "Power (W)"),
        ("cpu_utilization",    "CPU Util (%)"),
        ("memory_utilization", "Memory Util (%)"),
        ("response_time",      "Response Time (s)"),
    ]
    for key, label in key_metrics:
        vals    = [e["final_metrics"].get(key, 0) for e in episodes_data]
        ep_nums = list(range(1, len(vals) + 1))
        chart_df = pd.DataFrame({"Episode": ep_nums, label: vals})
        st.bar_chart(chart_df.set_index("Episode"), use_container_width=True)

# ─────────────────────────────────────────────
# PAGE: Algorithm Comparison
# ─────────────────────────────────────────────
elif page == "🏆 Algorithm Comparison":
    st.title("🏆 Algorithm Comparison")

    # Pareto plots
    st.markdown("### Pareto Analysis")
    pareto_dir = os.path.join(RESULTS_DIR, "pareto_analysis")
    pareto_plots = [
        ("pareto_power_consumption_vs_cpu_utilization.png", "Power vs CPU Utilization"),
        ("pareto_power_consumption_vs_utilization.png",     "Power vs Utilization"),
        ("pareto_response_time_vs_utilization.png",         "Response Time vs Utilization"),
    ]
    cols = st.columns(len(pareto_plots))
    for col, (fname, caption) in zip(cols, pareto_plots):
        img = load_image(os.path.join(pareto_dir, fname))
        if img:
            col.image(img, caption=caption, use_container_width=True)
        else:
            col.info(f"'{caption}' plot not found.")

    # Comparison plots
    st.markdown("### Metric Comparisons Across Task Sizes")
    comp_dir = os.path.join(RESULTS_DIR, "comparisons")
    comp_plots = [
        ("cpu_utilization_comparison.png",    "CPU Utilization"),
        ("memory_utilization_comparison.png", "Memory Utilization"),
        ("response_time_comparison.png",      "Response Time"),
        ("utilization_comparison.png",        "Overall Utilization"),
    ]
    c1, c2 = st.columns(2)
    for idx, (fname, title) in enumerate(comp_plots):
        img    = load_image(os.path.join(comp_dir, fname))
        target = c1 if idx % 2 == 0 else c2
        if img:
            target.image(img, caption=title, use_container_width=True)
        else:
            target.info(f"'{title}' plot not found.")

    # Energy comparison table + interactive chart
    st.markdown("### Energy Consumption vs Baselines")
    csv_path = os.path.join(RESULTS_DIR, "energy_consumption_comparison.csv")
    if os.path.exists(csv_path):
        df_cmp = pd.read_csv(csv_path)
        st.dataframe(df_cmp, use_container_width=True)

        imp_cols = [c for c in df_cmp.columns if c.startswith("Improvement_vs_")]
        if imp_cols and "Number_of_Tasks" in df_cmp.columns:
            st.markdown("#### Improvement (%) vs Each Baseline")
            imp_df = df_cmp.set_index("Number_of_Tasks")[imp_cols].copy()
            imp_df.columns = [c.replace("Improvement_vs_", "") for c in imp_df.columns]
            st.bar_chart(imp_df, use_container_width=True)
    else:
        st.info("Run the full experiment (all task sizes) to see algorithm comparison.")

# ─────────────────────────────────────────────
# Sidebar footer
# ─────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("📄 **IEEE TCSS 2024**")
st.sidebar.markdown("DOI: 10.1109/TCSS.2024.3508089")
st.sidebar.markdown("---")
st.sidebar.markdown(f"📁 Results dir: `{RESULTS_DIR}/`")
st.sidebar.markdown(f"📊 Available sizes: {sizes}")
