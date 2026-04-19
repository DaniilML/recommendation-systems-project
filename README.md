# RecSys Project

Сравнение трёх подходов к коллаборативной фильтрации на датасете MovieLens 10M.

## Результаты

| Модель | NDCG@10 | Recall@10 | Precision@10 | Δ vs Popularity |
|---|---|---|---|---|
| Popularity | 0.1187 | 0.0904 | 0.0870 | — |
| ALS | 0.2595 | 0.2498 | 0.2411 | +0.1408 |
| **NeuMF** | **0.2815** | **0.2680** | **0.2599** | **+0.1628** |

## Модели

- **Popularity** — baseline, рекомендует топ-K самых популярных фильмов
- **ALS** — матричная факторизация ([implicit](https://github.com/benfred/implicit)), factors=64, iterations=20
- **NeuMF** — Neural Matrix Factorization (GMF + MLP) с жанровыми эмбеддингами, обучается через BPR loss

## Структура проекта

```
RecSysProject/
├── data/
│   └── ml-10M100K/         # датасет MovieLens 10M (не в репозитории)
│       ├── ratings.dat
│       └── movies.dat
├── src/
│   ├── data.py             # загрузка, сплит, энкодинг, матрица взаимодействий
│   ├── metrics.py          # NDCG@K, Recall@K, Precision@K
│   └── ncf_model.py        # NeuMF, BPRDataset
├── notebooks/
│   ├── 01_als_+_baseline.ipynb
│   ├── 02_ncf_pytorch.ipynb
│   └── 03_comparison.ipynb # финальное сравнение с графиками
├── results/                # JSON с метриками
├── main.py                 # точка входа
└── requirements.txt
```

## Установка

```bash
pip install -r requirements.txt
```

Для обучения NeuMF рекомендуется GPU. Проект тестировался с PyTorch + CUDA.

## Данные

Скачать датасет [MovieLens 10M](https://grouplens.org/datasets/movielens/10m/) и распаковать в `data/ml-10M100K/`.

## Запуск

```bash
# все модели
python main.py

# одна модель
python main.py --model ncf
python main.py --model als
python main.py --model popularity

# другой топ-K
python main.py --k 20
```

Результаты сохраняются в `results/`

## Методология

- **Разбивка**: временной сплит 80/20 по timestamp
- **Фильтрация cold-start**: пользователи и фильмы с менее 5 оценками в train исключаются
- **Негативный сэмплинг**: BPRDataset генерирует 8 негативов на каждый позитив
- **Оценка**: метрики считаются только по пользователям из test, уже просмотренные фильтруются

## Параметры NeuMF

| Параметр | Значение |
|---|---|
| emb_dim | 64 |
| mlp_layers | (128, 64, 32) |
| epochs | 20 |
| dropout | 0.2 |
| n_neg | 8 |
| loss | BPR (softplus) |
| optimizer | Adam, lr=1e-3, weight_decay=1e-5 |
| lr_scheduler | ReduceLROnPlateau (patience=2, factor=0.5) |
