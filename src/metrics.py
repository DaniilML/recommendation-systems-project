import numpy as np
import pandas as pd


def _dcg(relevance: np.ndarray) -> float:
    positions = np.arange(1, len(relevance) + 1)
    return float(np.sum(relevance / np.log2(positions + 1)))


def ndcg_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    relevance = np.array([1.0 if item in relevant else 0.0 for item in recommended[:k]])
    ideal     = np.ones(min(len(relevant), k))
    idcg = _dcg(ideal)
    return _dcg(relevance) / idcg if idcg > 0 else 0.0


def recall_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / min(len(relevant), k) if relevant else 0.0


def precision_at_k(recommended: list, relevant: set, k: int = 10) -> float:
    hits = sum(1 for item in recommended[:k] if item in relevant)
    return hits / k


def evaluate(
    recommendations: dict[int, list[int]],
    test: pd.DataFrame,
    k: int = 10,
) -> dict[str, float]:
    relevant_items = test.groupby('user_idx')['item_idx'].apply(set).to_dict()

    ndcg_scores      = []
    recall_scores    = []
    precision_scores = []

    for user_idx, recs in recommendations.items():
        relevant = relevant_items.get(user_idx, set())
        if not relevant:
            continue
        ndcg_scores.append(ndcg_at_k(recs, relevant, k))
        recall_scores.append(recall_at_k(recs, relevant, k))
        precision_scores.append(precision_at_k(recs, relevant, k))

    return {
        f'NDCG@{k}':      round(np.mean(ndcg_scores), 4),
        f'Recall@{k}':    round(np.mean(recall_scores), 4),
        f'Precision@{k}': round(np.mean(precision_scores), 4),
    }