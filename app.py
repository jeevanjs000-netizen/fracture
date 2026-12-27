from pathlib import Path

import pandas as pd
import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt

from src.simulator import GRAPH
from src.inference import (
    build_distributions,
    infer_states,
    rank_roots
)
from src.intervention import rank_interventions
from src.information import rank_investigations


st.set_page_config(
    page_title="Fracture",
    page_icon="⚙️",
    layout="wide"
)


def label(node):
    if node is None:
        return "No action"

    return node.replace("_", " ").title()


@st.cache_resource
def load_distributions():
    return build_distributions()


DEFAULTS = {
    "order_intake": "No alert",
    "reference_data": "Unknown",
    "risk_checks": "Alert",
    "trade_capture": "Alert",
    "confirmation": "Unknown",
    "reconciliation": "Alert",
    "settlement": "Alert"
}

OPTIONS = {
    "Unknown": None,
    "No alert": False,
    "Alert": True
}


st.title("Fracture")
st.caption(
    "Operational failure intelligence and "
    "adaptive intervention optimization"
)

st.sidebar.header("Incident observations")

observations = {}

for node in GRAPH:
    choice = st.sidebar.selectbox(
        label(node),
        list(OPTIONS),
        index=list(OPTIONS).index(DEFAULTS[node])
    )

    observations[node] = OPTIONS[choice]

st.sidebar.header("Operational constraints")

budget = st.sidebar.slider(
    "Repair budget",
    0, 300, 200, step=5
)

horizon = st.sidebar.slider(
    "Recovery horizon (hours)",
    1, 12, 8
)

posterior = infer_states(
    observations,
    load_distributions()
)

roots = rank_roots(posterior)

interventions = rank_interventions(
    posterior, horizon, budget
)

investigations = rank_investigations(
    posterior, horizon, budget
)

root, probability = roots[0]
action, immediate_loss = interventions[0]


live, benchmark = st.tabs([
    "Live decision engine",
    "Benchmark evidence"
])


with live:
    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Most probable root",
        label(root)
    )

    c2.metric(
        "Root probability",
        f"{probability:.1%}"
    )

    c3.metric(
        "Immediate expected loss",
        f"{immediate_loss:,.2f}"
    )

    st.subheader("Recommended decision")

    if investigations and investigations[0][1] < immediate_loss:
        node, loss, branches = investigations[0]

        st.success(f"Investigate {label(node)} first")

        st.metric(
            "Net value of information",
            f"{immediate_loss - loss:,.2f}"
        )

        c1, c2 = st.columns(2)

        c1.info(
            f"Positive result "
            f"({branches[True]['probability']:.1%}): "
            f"{label(branches[True]['action'])}"
        )

        c2.info(
            f"Negative result "
            f"({branches[False]['probability']:.1%}): "
            f"{label(branches[False]['action'])}"
        )

    else:
        st.info(f"Intervene immediately: {label(action)}")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Dependency graph")

        graph = nx.DiGraph(GRAPH)

        positions = {
            "order_intake": (-1, 2),
            "reference_data": (1, 2),
            "risk_checks": (0, 1),
            "trade_capture": (0, 0),
            "confirmation": (-1, -1),
            "reconciliation": (1, -1),
            "settlement": (0, -2)
        }

        colors = {
            True: "#F87171",
            False: "#6EE7B7",
            None: "#FBBF24"
        }

        fig, ax = plt.subplots(figsize=(6, 5))

        nx.draw_networkx(
            graph,
            pos=positions,
            node_color=[
                colors[observations[n]]
                for n in graph.nodes
            ],
            node_size=2800,
            labels={
                n: n.replace("_", "\n")
                for n in graph.nodes
            },
            font_size=9,
            arrows=True,
            ax=ax
        )

        ax.axis("off")
        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Red: alert | Green: no alert | "
            "Yellow: unknown"
        )

    with c2:
        st.subheader("Root-cause probabilities")

        root_df = pd.DataFrame([
            {
                "System": label(node),
                "Probability (%)": p * 100
            }
            for node, p in roots
        ]).set_index("System")

        st.bar_chart(root_df, horizontal=True)

    st.subheader("Expected intervention losses")

    action_df = pd.DataFrame([
        {
            "Intervention": label(node),
            "Expected loss": loss
        }
        for node, loss in interventions
    ]).set_index("Intervention")

    st.bar_chart(action_df, horizontal=True)


with benchmark:
    st.subheader("Benchmark results")

    path = (
        Path(__file__).parent
        / "results"
        / "benchmark_summary.csv"
    )

    if path.exists():
        df = pd.read_csv(path)

        scenario = st.selectbox(
            "Stress scenario",
            df["scenario"].unique()
        )

        selected = df[
            df["scenario"] == scenario
        ]

        st.bar_chart(
            selected.set_index("policy")[["mean_loss"]],
            horizontal=True
        )

        adaptive = df[
            df["policy"] == "adaptive_loss"
        ]

        st.subheader("Adaptive strategy: confidence intervals")

        st.dataframe(
            adaptive[[
                "scenario",
                "saving_vs_immediate",
                "ci_low",
                "ci_high"
            ]].round(2),
            hide_index=True
        )

        st.caption(
            "Positive savings indicate improvement. "
            "Intervals spanning zero are inconclusive."
        )

    else:
        st.warning("Run the benchmark first.")


st.divider()

st.caption(
    "Research prototype using synthetic incidents, "
    "hypothetical costs and simplified recovery assumptions."
)