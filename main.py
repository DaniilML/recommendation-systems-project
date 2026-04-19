import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import json
import logging
import argparse
from pathlib import Path

import numpy as np
import torch
import implicit
from src.data import load_data, temporal_split, encode_ids, build_interaction_matrix, build_genre_features
from src.metrics import evaluate
from src.ncf_model import NeuMF, BPRDataset

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', datefmt='%H:%M:%S')
logger = logging.getLogger(__name__)


class Config:
    DATA_DIR = str(Path(__file__).parent / 'data' / 'ml-10M100K')
    RESULTS_DIR = str(Path(__file__).parent / 'results')

    ALS_PARAMS = dict(factors=64, regularization=0.01, iterations=20, random_state=42)
    NCF_PARAMS = dict(
        emb_dim=64,
        mlp_layers=(128, 64, 32),
        epochs=20,
        lr=1e-3,
        dropout=0.2,
        genre_emb_dim=16,
        batch_size=8192,
        n_neg=8,
        weight_decay=1e-5
    )


def run_popularity(train, test, k=10):
    """
    Baseline: рекомендует самые популярные фильмы по числу оценок в train.

    Args:
        train: DataFrame с тренировочными взаимодействиями (user_idx, item_idx).
        test:  DataFrame с тестовыми взаимодействиями.
        k:     Размер топ-K.

    Returns:
        dict: Метрики NDCG@K, Recall@K, Precision@K.
    """
    logger.info("[Popularity Baseline]")
    test_users = test['user_idx'].unique()
    seen = train.groupby('user_idx')['item_idx'].apply(set).to_dict()
    top = train.groupby('item_idx').size().nlargest(k).index.tolist()
    recs = {u: [i for i in top if i not in seen.get(u, set())][:k] for u in test_users}
    metrics= evaluate(recs, test, k=k)
    logger.info(f"NDCG@{k}: {metrics[f'NDCG@{k}']:.4f} | Recall@{k}: {metrics[f'Recall@{k}']:.4f}")
    return metrics


def run_als(train, test, k=10):
    """
    Коллаборативная фильтрация методом ALS.

    Args:
        train: DataFrame с тренировочными взаимодействиями (user_idx, item_idx).
        test:  DataFrame с тестовыми взаимодействиями.
        k:     Размер топ-K.

    Returns:
        dict: Метрики NDCG@K, Recall@K, Precision@K.
    """
    logger.info("[ALS]")
    matrix = build_interaction_matrix(train)
    model = implicit.als.AlternatingLeastSquares(**Config.ALS_PARAMS, use_gpu=False)
    model.fit(matrix)

    test_users = test['user_idx'].unique()
    recs = {}
    for u in test_users:
        ids, _ = model.recommend(u, matrix[u], N=k, filter_already_liked_items=True)
        recs[u] = ids.tolist()

    metrics = evaluate(recs, test, k=k)
    logger.info(f"NDCG@{k}: {metrics[f'NDCG@{k}']:.4f} | Recall@{k}: {metrics[f'Recall@{k}']:.4f}")
    return metrics


def run_ncf(train, test, n_users, n_items, item_genres, n_genres, k=10):
    """
    Обучает NeuMF с жанровыми эмбеддингами и возвращает метрики.

    Args:
        train:       DataFrame с тренировочными взаимодействиями (user_idx, item_idx).
        test:        DataFrame с тестовыми взаимодействиями.
        n_users:     Число уникальных пользователей.
        n_items:     Число уникальных фильмов.
        item_genres: Массив (n_items, max_genres) с индексами жанров.
        n_genres:    Общее число жанров.
        k:           Размер топ-K.

    Returns:
        dict: Метрики NDCG@K, Recall@K, Precision@K.
    """
    logger.info("[NeuMF]")
    p = Config.NCF_PARAMS
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    dataset = BPRDataset(train, n_items, n_neg=p['n_neg'])
    dataset.to(device) 

    model = NeuMF(
        n_users, n_items,
        emb_dim=p['emb_dim'],
        mlp_layers=p['mlp_layers'],
        dropout=p['dropout'],
        n_genres=n_genres,
        genre_emb_dim=p['genre_emb_dim'],
        item_genres=item_genres
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=p['lr'], weight_decay=p['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=2
    )
    n, bs = len(dataset), p['batch_size']
    n_batches = (n + bs - 1) // bs

    for epoch in range(1, p['epochs'] + 1):
        model.train()
        total_loss = 0.0
        perm = torch.randperm(n, device=device)  # перемешиваем индексы прямо на GPU
        for i in range(n_batches):
            idx        = perm[i * bs:(i + 1) * bs]
            pos_scores = model(dataset.users[idx], dataset.pos_items[idx])
            neg_scores = model(dataset.users[idx], dataset.neg_items[idx])
            # BPR: учим pos > neg, softplus численно стабильнее чем -log(sigmoid)
            loss = torch.nn.functional.softplus(neg_scores - pos_scores).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / n_batches
        scheduler.step(avg_loss)
        logger.info(
            f"Epoch {epoch:>2} | Loss: {avg_loss:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}"
        )

    all_items = torch.arange(n_items, device=device)
    seen = train.groupby('user_idx')['item_idx'].apply(set).to_dict()
    test_users = test['user_idx'].unique()
    recs = {}

    model.eval()
    with torch.no_grad():
        for u in test_users:
            scores = model(
                torch.full((n_items,), u, dtype=torch.long, device=device),
                all_items
            ).cpu().numpy()
            for item in seen.get(u, set()):
                scores[item] = -np.inf
            top = np.argpartition(scores, -k)[-k:]
            recs[u] = top[np.argsort(scores[top])[::-1]].tolist()

    metrics = evaluate(recs, test, k=k)
    logger.info(f"NDCG@{k}: {metrics[f'NDCG@{k}']:.4f} | Recall@{k}: {metrics[f'Recall@{k}']:.4f}")
    return metrics


def main(args):
    logger.info("=== RecSys Pipeline ===")
    logger.info(f"Загрузка данных из {Config.DATA_DIR}...")
    ratings, movies = load_data(Config.DATA_DIR)

    logger.info("Разбивка на train/test...")
    train, test = temporal_split(ratings)
    train, test, user2idx, item2idx = encode_ids(train, test)

    n_users = train['user_idx'].max() + 1
    n_items = train['item_idx'].max() + 1
    genre2idx, item_genres = build_genre_features(movies, item2idx)
    n_genres = len(genre2idx)

    logger.info(f"Train: {len(train):,} | Test: {len(test):,} | Users: {n_users:,} | Items: {n_items:,}")

    os.makedirs(Config.RESULTS_DIR, exist_ok=True)
    all_metrics = {}

    if args.model in ('all', 'popularity'):
        all_metrics['Popularity'] = run_popularity(train, test, k=args.k)
        with open(f'{Config.RESULTS_DIR}/popularity_metrics.json', 'w') as f:
            json.dump({'model': 'Popularity', 'metrics': all_metrics['Popularity']}, f, indent=2)

    if args.model in ('all', 'als'):
        all_metrics['ALS'] = run_als(train, test, k=args.k)
        with open(f'{Config.RESULTS_DIR}/als_metrics.json', 'w') as f:
            json.dump({'model': 'ALS', 'params': Config.ALS_PARAMS, 'metrics': all_metrics['ALS']}, f, indent=2)

    if args.model in ('all', 'ncf'):
        all_metrics['NeuMF'] = run_ncf(train, test, n_users, n_items, item_genres, n_genres, k=args.k)
        with open(f'{Config.RESULTS_DIR}/ncf_metrics.json', 'w') as f:
            json.dump({'model': 'NeuMF', 'params': Config.NCF_PARAMS, 'metrics': all_metrics['NeuMF']}, f, indent=2)

    logger.info("====== Итоговые результаты ======")
    logger.info(f"{'Модель':<20} {'NDCG@'+str(args.k):<12} {'Recall@'+str(args.k):<12} {'Precision@'+str(args.k)}")
    for name, m in all_metrics.items():
        logger.info(f"{name:<20} {m[f'NDCG@{args.k}']:<12.4f} {m[f'Recall@{args.k}']:<12.4f} {m[f'Precision@{args.k}']:.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='RecSys Pipeline')
    parser.add_argument('--model', default='all', choices=['all', 'popularity', 'als', 'ncf'], help='Какую модель запустить')
    parser.add_argument('--k', type=int, default=10, help='Топ-K для метрик')
    main(parser.parse_args())
