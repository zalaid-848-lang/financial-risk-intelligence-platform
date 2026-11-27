"""Streamlit analyst dashboard for the local FRIP registry."""

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from frip.common.data import DataError
from frip.common.registry import Registry
from frip.platform import explain, monitor, predict

NAMES = {"credit": "Credit Risk", "fraud": "Fraud Detection", "aml": "AML"}
SCORE_COLUMNS = {"credit": "pd", "fraud": "risk_score", "aml": "risk_score"}
CREDIT_EXAMPLE = "SK_ID_CURR,AMT_CREDIT,AMT_INCOME_TOTAL,EXT_SOURCE_2,LGD\n100001,450000,175000,0.62,0.45"
AML_EXAMPLE = "time,sender,receiver,amount,transaction_type\n1,A01,A02,180,TRANSFER\n2,A02,A03,450,TRANSFER"


def show_metrics(report, domain):
    test = report["test"]
    columns = st.columns(4)
    values = [
        ("Holdout rows", f"{test['rows']:,}"),
        ("Flagged", f"{test['alerts']:,} · {test['alert_rate']:.1%}"),
        ("Average precision", f"{test['average_precision']:.3f}" if test.get("average_precision") is not None else "Unavailable"),
    ]
    if domain == "credit":
        values.append(("Brier score", f"{test['brier_score']:.3f}"))
    elif domain == "fraud":
        values.append(("Scenario cost", f"{test['scenario_cost']:,.0f}"))
    else:
        values.append(("Review threshold", f"{report['threshold']:.3f}"))
    for column, (label, value) in zip(columns, values):
        column.metric(label, value)


def draw_network(network):
    if not network["edges"]:
        st.info("No flagged transactions in the holdout.")
        return
    graph = nx.DiGraph()
    for row in network["edges"]:
        graph.add_edge(row["sender"], row["receiver"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    layout = nx.spring_layout(graph, seed=42)
    nx.draw_networkx(
        graph, pos=layout, ax=ax, node_color="#71ccbc", edge_color="#778c98",
        node_size=280, arrowsize=12, width=0.8, with_labels=len(graph) <= 30, font_size=8,
    )
    ax.set_axis_off()
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        f"{network['accounts']} accounts · {network['directed_edges']} directed edges · "
        f"{network['weak_components']} weakly connected components"
    )
    st.dataframe(network["edges"], hide_index=True, width="stretch")


def show_results(report, preview, card, domain):
    st.subheader("Holdout evaluation")
    show_metrics(report, domain)
    st.caption(f"{report['selected_model'].replace('_', ' ').title()} · {report['split']}")
    comparison = pd.DataFrame.from_dict(report["validation"], orient="index")
    display = [column for column in ("average_precision", "pr_auc", "roc_auc", "brier_score", "f1", "scenario_cost", "alert_rate") if column in comparison]
    with st.expander("Validation model comparison", expanded=True):
        st.dataframe(comparison[display].rename_axis("Model"), width="stretch")
    if domain == "credit":
        reliability = pd.DataFrame(report["reliability"])
        st.subheader("PD calibration")
        st.scatter_chart(reliability, x="mean_pd", y="observed_rate", size="rows")
        scenario = report["loss_scenario"]
        st.caption(
            f"Assumed LGD {scenario['assumed_lgd']:.0%} · Holdout expected loss "
            f"{scenario['holdout_expected_loss_sum']:,.2f} across {scenario['holdout_rows_with_expected_loss']:,} rows"
        )
    else:
        with st.expander("Chronological backtest"):
            st.dataframe(pd.DataFrame(report["backtest"]), hide_index=True, width="stretch")
    if domain == "aml":
        st.subheader("Alert network")
        st.caption("Directed transaction links for up to 50 of the highest-scoring flagged holdout rows.")
        draw_network(report["alert_network"])
    st.subheader("Holdout preview")
    st.dataframe(preview, hide_index=True, width="stretch")
    st.download_button("Download preview", preview.to_csv(index=False), file_name=f"{domain}_holdout.csv")
    with st.expander("Model card and data quality"):
        st.markdown(card)
        st.json(report["data_quality"], expanded=False)
        st.download_button("Download model card", card, file_name=f"{domain}_model_card.md")


def show_scoring(registry, domain):
    st.subheader("Score a batch")
    if domain in ("credit", "aml"):
        example = CREDIT_EXAMPLE if domain == "credit" else AML_EXAMPLE
        st.download_button("Download example CSV", example, file_name=f"{domain}_example.csv")
    else:
        template = ",".join(["Time", "Amount", *[f"V{i}" for i in range(1, 29)]])
        st.download_button("Download CSV header", template + "\n", file_name="fraud_header.csv")
    source = st.file_uploader("Scoring CSV", type="csv", key=f"{domain}_scoring")
    history = st.file_uploader("Earlier AML transactions", type="csv", key="aml_history") if domain == "aml" else None
    if domain == "aml":
        st.caption("Provide prior transactions to seed the account graph. History must end before the scoring batch starts.")
    explain_row = st.checkbox("Explain the first row with SHAP")
    if source is None or not st.button("Score batch", type="primary"):
        return
    try:
        records = pd.read_csv(source, dtype="string" if domain == "aml" else None)
        past = pd.read_csv(history, dtype="string") if history is not None else None
        artifact = registry.load(domain)
        result = predict(artifact, records, past)
        st.metric("Flagged records", f"{result['flagged'].sum():,} of {len(result):,}")
        st.dataframe(result, hide_index=True, width="stretch")
        st.download_button("Download scored records", result.to_csv(index=False), file_name=f"{domain}_scores.csv", on_click="ignore")
        drift = monitor(artifact, records, past)
        with st.expander("Batch drift"):
            st.caption("PSI uses the training distribution. Review flags start at 0.20 and small batches can fluctuate.")
            st.dataframe(drift["drift"], hide_index=True, width="stretch")
        if explain_row:
            row = explain(artifact, records.iloc[:1], past)[0]
            st.subheader("First-row score explanation")
            st.caption(f"Score {row['score']:.4f} · Training reference {row['base_value']:.4f}")
            contributions = pd.Series(row["contributions"], name="SHAP contribution").head(12)
            st.bar_chart(contributions, horizontal=True)
    except (DataError, OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeError) as error:
        st.error(str(error))


def main():
    st.set_page_config(page_title="FRIP · Financial Risk Intelligence Platform", layout="wide")
    st.markdown("""
        <style>
        .block-container {padding-top: 2rem; max-width: 1240px}
        [data-testid="stMetric"] {border: 1px solid rgba(127, 148, 156, .35);
        border-radius: 12px; padding: 13px 16px;}
        </style>
        """, unsafe_allow_html=True)
    registry = Registry()
    st.title("Financial Risk Intelligence Platform")
    domain = st.segmented_control("Risk domain", list(NAMES), format_func=NAMES.__getitem__, default="credit")
    if domain is None:
        st.info("Select a risk domain to view its model.")
        return
    if not registry.available(domain):
        st.info(f"Train the {NAMES[domain]} model or run `frip demo` to populate the registry.")
        return
    report, preview, card = registry.bundle(domain)
    st.caption(f"{report['dataset']} · Model {report['version']}")
    evaluation, scoring = st.tabs(["Model evaluation", "Batch scoring"])
    with evaluation:
        show_results(report, preview, card, domain)
    with scoring:
        show_scoring(registry, domain)


main()
