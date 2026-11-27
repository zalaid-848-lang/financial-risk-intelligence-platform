"""Causal account-graph features for transaction streams."""

import math

import networkx as nx
import numpy as np
import pandas as pd


NUMERIC = (
    "log_amount", "sent_count", "received_count", "sender_counterparties", "receiver_counterparties",
    "prior_pair_count", "prior_reverse_count", "two_hop_return_paths", "sender_pass_through",
    "amount_to_sender_mean",
)


def transaction_features(transactions: pd.DataFrame) -> pd.DataFrame:
    graph = nx.DiGraph()
    sent, received, sent_amount, received_amount = {}, {}, {}, {}
    values = np.empty((len(transactions), len(NUMERIC)))
    ordered = transactions.sort_values("time", kind="stable")
    for _, batch in ordered.groupby("time", sort=False):
        rows = list(batch[["sender", "receiver", "amount"]].itertuples(name=None))
        for index, sender, receiver, amount in rows:
            outgoing = sent.get(sender, 0)
            outgoing_amount = sent_amount.get(sender, 0)
            prior = graph.get_edge_data(sender, receiver, default={}).get("count", 0)
            reverse = graph.get_edge_data(receiver, sender, default={}).get("count", 0)
            return_paths = 0
            if sender in graph and receiver in graph:
                return_paths = sum(
                    node not in (sender, receiver)
                    for node in graph.succ[receiver].keys() & graph.pred[sender].keys()
                )
            values[index] = (
                math.log1p(amount),
                outgoing,
                received.get(receiver, 0),
                graph.out_degree(sender) if sender in graph else 0,
                graph.in_degree(receiver) if receiver in graph else 0,
                prior,
                reverse,
                return_paths,
                math.log1p(outgoing_amount) - math.log1p(received_amount.get(sender, 0)),
                math.log1p(amount) - math.log1p(outgoing_amount / max(outgoing, 1)),
            )
        for _, sender, receiver, amount in rows:
            previous = graph.get_edge_data(sender, receiver, default={}).get("count", 0)
            graph.add_edge(sender, receiver, count=previous + 1)
            sent[sender] = sent.get(sender, 0) + 1
            received[receiver] = received.get(receiver, 0) + 1
            sent_amount[sender] = sent_amount.get(sender, 0) + amount
            received_amount[receiver] = received_amount.get(receiver, 0) + amount
    return pd.DataFrame(values, columns=NUMERIC, index=transactions.index)


def alert_network(rows: pd.DataFrame) -> dict:
    graph = nx.DiGraph()
    for row in rows.itertuples(index=False):
        edge = graph.get_edge_data(row.sender, row.receiver, default={"transactions": 0, "total_amount": 0.0})
        graph.add_edge(
            row.sender, row.receiver,
            transactions=edge["transactions"] + 1,
            total_amount=edge["total_amount"] + row.amount,
        )
    return {
        "accounts": graph.number_of_nodes(),
        "directed_edges": graph.number_of_edges(),
        "weak_components": nx.number_weakly_connected_components(graph),
        "edges": [
            {"sender": start, "receiver": end, **attributes}
            for start, end, attributes in graph.edges(data=True)
        ],
    }
