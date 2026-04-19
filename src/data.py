import os
import logging

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

logger = logging.getLogger(__name__)


def load_data(data_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Папка с данными не найдена: {data_dir}")

    ratings_path = os.path.join(data_dir, 'ratings.dat')
    movies_path  = os.path.join(data_dir, 'movies.dat')

    for path in (ratings_path, movies_path):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Файл не найден: {path}")

    try:
        ratings = pd.read_csv(
            ratings_path,
            sep='::',
            names=['userId', 'movieId', 'rating', 'timestamp'],
            engine='python'
        )
    except Exception as e:
        raise ValueError(f"Ошибка при чтении ratings.dat: {e}") from e

    try:
        movies = pd.read_csv(
            movies_path,
            sep='::',
            names=['movieId', 'title', 'genres'],
            engine='python',
            encoding='latin-1'
        )
    except Exception as e:
        raise ValueError(f"Ошибка при чтении movies.dat: {e}") from e

    if ratings.empty:
        raise ValueError("ratings.dat прочитан, но DataFrame пустой")

    logger.info(f"Loaded {len(ratings):,} ratings and {len(movies):,} movies")
    return ratings, movies


def temporal_split(ratings: pd.DataFrame, ratio: float = 0.8, min_ratings: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < ratio < 1.0:
        raise ValueError(f"ratio должен быть в диапазоне (0, 1), получено: {ratio}")
    if min_ratings < 1:
        raise ValueError(f"min_ratings должен быть >= 1, получено: {min_ratings}")
    if 'timestamp' not in ratings.columns:
        raise ValueError("DataFrame не содержит колонку 'timestamp'")

    ratings_sorted = ratings.sort_values('timestamp')
    split_idx = int(len(ratings_sorted) * ratio)

    train = ratings_sorted.iloc[:split_idx].copy()
    test  = ratings_sorted.iloc[split_idx:].copy()
    train_user_counts  = train.groupby('userId').size()
    train_movie_counts = train.groupby('movieId').size()

    valid_users  = train_user_counts[train_user_counts  >= min_ratings].index
    valid_movies = train_movie_counts[train_movie_counts >= min_ratings].index

    train = train[train['userId'].isin(valid_users) & train['movieId'].isin(valid_movies)].copy()
    test  = test[test['userId'].isin(train['userId']) & test['movieId'].isin(train['movieId'])].copy()

    return train, test


def encode_ids(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """Перекодирует userId и movieId в индексы."""
    user2idx = {uid: idx for idx, uid in enumerate(train['userId'].unique())}
    item2idx = {iid: idx for idx, iid in enumerate(train['movieId'].unique())}

    for df in (train, test):
        df['user_idx'] = df['userId'].map(user2idx)
        df['item_idx'] = df['movieId'].map(item2idx)

    return train, test, user2idx, item2idx


def build_interaction_matrix(train: pd.DataFrame) -> csr_matrix:
    """матрица (users x items) со значениями рейтинга для ALS."""
    n_users = train['user_idx'].max() + 1
    n_items = train['item_idx'].max() + 1
    return csr_matrix(
        (train['rating'].values, (train['user_idx'].values, train['item_idx'].values)),
        shape=(n_users, n_items)
    )


def build_genre_features(movies: pd.DataFrame, item2idx: dict) -> tuple[dict, np.ndarray]:
    """
    Кодирует жанры фильмов.
    Возвращает genre2idx и item_genres с 0-паддингом.
    """
    all_genres = set()
    for g in movies['genres']:
        all_genres.update(g.split('|'))
    all_genres.discard('(no genres listed)')

    genre2idx = {g: i + 1 for i, g in enumerate(sorted(all_genres))}  # 0 = padding

    n_items = len(item2idx)
    movie_genres = {}
    for _, row in movies.iterrows():
        if row['movieId'] in item2idx:
            idx = item2idx[row['movieId']]
            genres = [genre2idx[g] for g in row['genres'].split('|') if g in genre2idx]
            if genres:
                movie_genres[idx] = genres

    max_genres = max(len(g) for g in movie_genres.values()) if movie_genres else 1
    item_genres = np.zeros((n_items, max_genres), dtype=np.int64)
    for item_idx, genres in movie_genres.items():
        item_genres[item_idx, :len(genres)] = genres

    return genre2idx, item_genres