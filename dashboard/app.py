"""
Streamlit Dashboard for the Agentic AI Fraud Detection System.

Displays real-time alerts, agent investigation traces,
graph visualizations, and case management interface.

Run with: streamlit run dashboard/app.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

from src.pipeline.fraud_pipeline import FraudDetectionPipeline


st.set_page_config(
    page_title="Agentic AI Fraud Detection",
    page_icon="*",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_pipeline():
    """Initialize the pipeline (cached across reruns)."""
    pipeline = FraudDetectionPipeline()
    pipeline.initialize()
    return pipeline


def main():
    st.title("Agentic AI Fraud Detection System")
    st.caption("Multi-Layer Detection with Autonomous AI Agents")

    # Sidebar
    with st.sidebar:
        st.header("Controls")
        page = st.radio(
            "Navigation",
            ["Overview", "Live Detection", "Agent Traces", "Graph Analysis", "Case Management"],
        )
        st.divider()
        st.caption("Powered by Agentic AI on AWS")

    # Initialize pipeline
    with st.spinner("Initializing fraud detection pipeline..."):
        pipeline = get_pipeline()

    data = pipeline.get_dashboard_data()

    if page == "Overview":
        render_overview(pipeline, data)
    elif page == "Live Detection":
        render_live_detection(pipeline)
    elif page == "Agent Traces":
        render_agent_traces(pipeline, data)
    elif page == "Graph Analysis":
        render_graph_analysis(pipeline, data)
    elif page == "Case Management":
        render_case_management(pipeline, data)


def render_overview(pipeline, data):
    """System overview dashboard."""
    st.header("System Overview")

    # Key metrics
    col1, col2, col3, col4 = st.columns(4)
    stats = data["agent_stats"]
    ml = data["pipeline_stats"]["ml_metrics"]

    col1.metric("Transactions Processed", stats["total_processed"])
    col2.metric("Fraud Rings Detected", data["graph_stats"]["num_fraud_rings"])
    col3.metric("ML AUC-ROC", f"{ml.get('auc_roc', 0):.3f}")
    col4.metric("Decline Rate", f"{stats['decline_rate']:.1%}")

    st.divider()

    # Decision distribution
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Decision Distribution")
        if stats["total_processed"] > 0:
            decision_data = pd.DataFrame({
                "Decision": ["Approved", "Investigated", "Declined"],
                "Count": [stats["approved"], stats["investigated"], stats["declined"]],
            })
            fig = px.pie(
                decision_data, names="Decision", values="Count",
                color="Decision",
                color_discrete_map={"Approved": "#2ecc71", "Investigated": "#f39c12", "Declined": "#e74c3c"},
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No transactions processed yet. Use 'Live Detection' to analyze transactions.")

    with col_right:
        st.subheader("Feature Importance (XGBoost)")
        importance = data["feature_importance"]
        if importance:
            imp_df = pd.DataFrame(
                [{"Feature": k, "Importance": v} for k, v in importance.items()]
            ).head(10)
            fig = px.bar(
                imp_df, x="Importance", y="Feature", orientation="h",
                color="Importance", color_continuous_scale="RdYlGn_r",
            )
            fig.update_layout(height=350, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig, use_container_width=True)

    # Graph stats
    st.subheader("Entity Graph Statistics")
    gs = data["graph_stats"]
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Nodes", gs["total_nodes"])
    col2.metric("Edges", gs["total_edges"])
    col3.metric("Communities", gs["num_communities"])
    col4.metric("Density", f"{gs['graph_density']:.4f}")

    # Fraud rings table
    if data["fraud_rings"]:
        st.subheader("Detected Fraud Rings")
        rings_df = pd.DataFrame(data["fraud_rings"])
        rings_df = rings_df.drop(columns=["users"], errors="ignore")
        st.dataframe(rings_df, use_container_width=True)


def render_live_detection(pipeline):
    """Live transaction analysis."""
    st.header("Live Transaction Detection")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Run Detection")
        scenario = st.selectbox(
            "Scenario",
            ["fraud_ring", "account_takeover", "synthetic_identity", "normal"],
        )
        num_samples = st.slider("Number of samples", 1, 20, 5)

        if st.button("Analyze Transactions", type="primary"):
            txns = pipeline.transactions[pipeline.transactions["fraud_type"] == scenario]
            if len(txns) == 0:
                st.warning(f"No {scenario} transactions found.")
                return

            sample = txns.sample(min(num_samples, len(txns)), random_state=42)
            results = []

            progress = st.progress(0)
            for i, (_, row) in enumerate(sample.iterrows()):
                result = pipeline.process_transaction(row.to_dict())
                results.append(result)
                progress.progress((i + 1) / len(sample))

            st.session_state["detection_results"] = results

    with col2:
        st.subheader("Results")
        results = st.session_state.get("detection_results", [])
        if results:
            results_df = pd.DataFrame(results)

            # Score distribution
            fig = px.bar(
                results_df, x="transaction_id", y="composite_score",
                color="decision",
                color_discrete_map={"approve": "#2ecc71", "investigate": "#f39c12", "decline": "#e74c3c"},
                title="Risk Scores by Transaction",
            )
            fig.update_layout(height=350, xaxis_tickangle=-45)
            fig.update_xaxes(ticktext=[tid[:8] + "..." for tid in results_df["transaction_id"]])
            st.plotly_chart(fig, use_container_width=True)

            # Details table
            display_cols = ["transaction_id", "user_id", "amount", "composite_score", "decision"]
            st.dataframe(
                results_df[display_cols].style.format(
                    {"composite_score": "{:.3f}", "amount": "${:.2f}"}
                ),
                use_container_width=True,
            )


def render_agent_traces(pipeline, data):
    """Agent investigation trace viewer."""
    st.header("Agent Investigation Traces")

    cases = data["recent_cases"]
    if not cases:
        st.info("No cases yet. Run detection first.")
        return

    # Filter to cases with traces
    flagged_cases = [c for c in cases if c.get("decision") != "approve"]

    if not flagged_cases:
        flagged_cases = cases[:10]

    selected_idx = st.selectbox(
        "Select case",
        range(len(flagged_cases)),
        format_func=lambda i: (
            f"[{flagged_cases[i]['decision'].upper()}] "
            f"Txn: {flagged_cases[i]['transaction_id'][:12]}... "
            f"Score: {flagged_cases[i]['composite_score']:.3f}"
        ),
    )

    case = flagged_cases[selected_idx]

    # Case summary
    col1, col2, col3 = st.columns(3)
    col1.metric("Composite Score", f"{case['composite_score']:.3f}")
    col2.metric("Decision", case["decision"].upper())
    col3.metric("User", case["user_id"])

    # Case report
    st.subheader("Case Report")
    st.text(case.get("case_report", "No report available"))

    # Agent traces
    st.subheader("Agent Reasoning Traces")
    traces = case.get("agent_traces", [])
    if traces:
        for trace in traces:
            if isinstance(trace, dict):
                action = trace.get("action", "unknown")
                icon = {"think": "[THINK]", "observe": "[OBSERVE]"}.get(action, "[ACT]")
                reasoning = trace.get("reasoning", "")
                result = trace.get("result", "")
                content = reasoning if reasoning else result

                st.markdown(
                    f"**Step {trace.get('step', '?')}** `{trace.get('agent_name', '')}` "
                    f"`{icon}` {content}"
                )

    # Risk score breakdown
    st.subheader("Risk Score Breakdown")
    scores = case.get("risk_scores", [])
    if scores:
        score_data = []
        for s in scores:
            if isinstance(s, dict):
                score_data.append({
                    "Agent": s.get("source", "unknown"),
                    "Score": s.get("score", 0),
                    "Confidence": s.get("confidence", 0),
                })

        if score_data:
            fig = px.bar(
                pd.DataFrame(score_data),
                x="Agent", y="Score",
                color="Confidence",
                color_continuous_scale="Viridis",
                title="Per-Agent Risk Scores",
            )
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True)


def render_graph_analysis(pipeline, data):
    """Graph-based analysis visualization."""
    st.header("Entity Relationship Graph Analysis")

    # Fraud rings
    st.subheader("Fraud Ring Analysis")
    rings = data["fraud_rings"]
    if rings:
        selected_ring = st.selectbox(
            "Select fraud ring",
            range(len(rings)),
            format_func=lambda i: (
                f"Ring {rings[i]['ring_id']} - {rings[i]['size']} members "
                f"(risk: {rings[i]['risk_score']:.3f})"
            ),
        )

        ring = rings[selected_ring]

        col1, col2, col3 = st.columns(3)
        col1.metric("Ring Size", ring["size"])
        col2.metric("Risk Score", f"{ring['risk_score']:.3f}")
        col3.metric("Shared Devices", ring["shared_devices"])

        # Graph visualization for selected ring
        st.subheader("Ring Network Visualization")
        if ring["users"]:
            _render_ring_graph(pipeline, ring["users"][0])
    else:
        st.info("No fraud rings detected.")

    # Entity lookup
    st.divider()
    st.subheader("Entity Investigation")
    entity_id = st.text_input("Enter entity ID (e.g., user_0985)")
    if entity_id and st.button("Investigate"):
        result = pipeline.graph_analyzer.investigate_entity(entity_id)
        st.json(result.to_dict())

        subgraph = pipeline.graph_analyzer.get_subgraph_data(entity_id)
        if subgraph["nodes"]:
            _render_subgraph(subgraph)


def _render_ring_graph(pipeline, seed_user: str):
    """Render a fraud ring as a plotly network graph."""
    subgraph_data = pipeline.graph_analyzer.get_subgraph_data(seed_user, max_depth=2)

    if not subgraph_data["nodes"]:
        st.warning("No graph data available for this entity.")
        return

    _render_subgraph(subgraph_data)


def _render_subgraph(subgraph_data: dict):
    """Render a subgraph using plotly."""
    G = nx.Graph()
    for node in subgraph_data["nodes"]:
        G.add_node(node["id"], **node)
    for edge in subgraph_data["edges"]:
        G.add_edge(edge["source"], edge["target"])

    # Limit for performance
    if G.number_of_nodes() > 150:
        st.warning(f"Graph too large ({G.number_of_nodes()} nodes). Showing top 150.")
        nodes_by_degree = sorted(G.degree(), key=lambda x: x[1], reverse=True)[:150]
        G = G.subgraph([n for n, _ in nodes_by_degree])

    pos = nx.spring_layout(G, seed=42, k=2)

    # Node colors by type
    color_map = {
        "user": "#3498db",
        "device": "#e74c3c",
        "ip": "#f39c12",
        "merchant": "#2ecc71",
        "email": "#9b59b6",
        "phone": "#1abc9c",
    }

    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(
        x=edge_x, y=edge_y, mode="lines",
        line=dict(width=0.5, color="#888"),
        hoverinfo="none",
    )

    node_x, node_y, node_color, node_text, node_size = [], [], [], [], []
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        ntype = G.nodes[node].get("type", "unknown")
        node_color.append(color_map.get(ntype, "#95a5a6"))
        node_text.append(f"{node} ({ntype})")
        node_size.append(15 if ntype == "user" else 8)

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode="markers",
        marker=dict(size=node_size, color=node_color, line=dict(width=1, color="#fff")),
        text=node_text, hoverinfo="text",
    )

    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            showlegend=False,
            hovermode="closest",
            margin=dict(b=0, l=0, r=0, t=0),
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            height=500,
        ),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Legend
    legend_text = " | ".join([f"{ntype}: {color}" for ntype, color in color_map.items()])
    st.caption(f"Node types - User (blue) | Device (red) | IP (orange) | Merchant (green) | Email (purple) | Phone (teal)")


def render_case_management(pipeline, data):
    """Case management interface."""
    st.header("Case Management")

    cases = data["recent_cases"]
    if not cases:
        st.info("No cases available. Run detection to generate cases.")

        if st.button("Run Demo Scenarios", type="primary"):
            with st.spinner("Running demo scenarios..."):
                scenarios = pipeline.run_demo_scenarios()
                st.success(f"Processed {sum(s['sample_size'] for s in scenarios.values())} transactions")
                st.rerun()
        return

    # Filter controls
    col1, col2 = st.columns(2)
    with col1:
        decision_filter = st.multiselect(
            "Filter by decision",
            ["approve", "investigate", "decline"],
            default=["investigate", "decline"],
        )
    with col2:
        min_score = st.slider("Minimum risk score", 0.0, 1.0, 0.0)

    # Filter cases
    filtered = [
        c for c in cases
        if c.get("decision") in decision_filter
        and c.get("composite_score", 0) >= min_score
    ]

    st.write(f"Showing {len(filtered)} of {len(cases)} cases")

    if not filtered:
        st.info("No cases match the current filters.")
        return

    # Cases table
    cases_df = pd.DataFrame([
        {
            "Alert ID": c.get("alert_id", ""),
            "Transaction": c.get("transaction_id", "")[:12] + "...",
            "User": c.get("user_id", ""),
            "Score": c.get("composite_score", 0),
            "Decision": c.get("decision", "").upper(),
            "Time": c.get("timestamp", ""),
        }
        for c in filtered
    ])

    st.dataframe(
        cases_df.style.format({"Score": "{:.3f}"}).map(
            lambda v: "background-color: #e74c3c; color: white" if v == "DECLINE"
            else "background-color: #f39c12; color: white" if v == "INVESTIGATE"
            else "",
            subset=["Decision"],
        ),
        use_container_width=True,
    )

    # Detailed view
    if filtered:
        st.subheader("Case Detail")
        idx = st.number_input("Case index", 0, len(filtered) - 1, 0)
        case = filtered[idx]

        with st.expander("Full Case Report", expanded=True):
            st.text(case.get("case_report", "No report"))

        with st.expander("Agent Traces"):
            for trace in case.get("agent_traces", []):
                if isinstance(trace, dict):
                    st.markdown(
                        f"`{trace.get('agent_name', '')}` Step {trace.get('step', '')} "
                        f"**{trace.get('action', '')}**: {trace.get('reasoning', '') or trace.get('result', '')}"
                    )

        with st.expander("Raw Data"):
            st.json(case)


if __name__ == "__main__":
    main()
