import numpy as np
import torch
import torch.nn as nn


class BPRDataset:
    """
    Для ускорения обучения использую GPU-resident датасет
    """

    def __init__(self, train_df, n_items, n_neg=8, seed=42):
        rng = np.random.default_rng(seed)
        pos_users = train_df['user_idx'].values
        pos_items = train_df['item_idx'].values
        n = len(pos_users)

        seen = train_df.groupby('user_idx')['item_idx'].apply(set).to_dict()

        rep_users = np.repeat(pos_users, n_neg)
        rep_items = np.repeat(pos_items, n_neg)
        neg_items = rng.integers(0, n_items, size=n * n_neg)

        for i in range(len(rep_users)):
            while neg_items[i] in seen.get(rep_users[i], set()):
                neg_items[i] = rng.integers(0, n_items)

        self.users = torch.from_numpy(rep_users).long()
        self.pos_items = torch.from_numpy(rep_items).long()
        self.neg_items = torch.from_numpy(neg_items).long()

    def to(self, device):
        self.users = self.users.to(device)
        self.pos_items = self.pos_items.to(device)
        self.neg_items = self.neg_items.to(device)
        return self

    def __len__(self):
        return len(self.users)


class NeuMF(nn.Module):
    """
    Neural Matrix Factorization:
    GMF ветка + MLP ветка > объединение > выход.
    """

    def __init__(self, n_users, n_items, emb_dim=64, mlp_layers=(128, 64, 32),
                 dropout=0.2, n_genres=0, genre_emb_dim=16, item_genres=None):
        super().__init__()

        self.user_emb_gmf = nn.Embedding(n_users, emb_dim)
        self.item_emb_gmf = nn.Embedding(n_items, emb_dim)
        self.user_emb_mlp = nn.Embedding(n_users, emb_dim)
        self.item_emb_mlp = nn.Embedding(n_items, emb_dim)

        if n_genres > 0 and item_genres is not None:
            self.genre_emb  = nn.Embedding(n_genres + 1, genre_emb_dim, padding_idx=0)
            self.genre_proj = nn.Linear(genre_emb_dim, emb_dim, bias=False)
            self.register_buffer('item_genres', torch.from_numpy(item_genres).long())
        else:
            self.genre_emb = None

        mlp = []
        in_size = emb_dim * 2
        for out_size in mlp_layers:
            mlp += [nn.Linear(in_size, out_size), nn.ReLU(), nn.Dropout(dropout)]
            in_size = out_size
        self.mlp = nn.Sequential(*mlp)

        self.output = nn.Linear(emb_dim + mlp_layers[-1], 1)
        self._init_weights()

    def _init_weights(self):
        for emb in (self.user_emb_gmf, self.item_emb_gmf,
                    self.user_emb_mlp, self.item_emb_mlp):
            nn.init.normal_(emb.weight, std=0.01)

    def _genre_vec(self, item):
        genre_idx = self.item_genres[item]
        genre_e = self.genre_emb(genre_idx)
        mask = (genre_idx != 0).float().unsqueeze(-1)
        pooled = (genre_e * mask).sum(1) / mask.sum(1).clamp(1)
        return self.genre_proj(pooled)

    def forward(self, user, item):
        item_gmf = self.item_emb_gmf(item)
        item_mlp = self.item_emb_mlp(item)

        if self.genre_emb is not None:
            gv = self._genre_vec(item)
            item_gmf = item_gmf + gv
            item_mlp = item_mlp + gv

        gmf_out = self.user_emb_gmf(user) * item_gmf
        mlp_in = torch.cat([self.user_emb_mlp(user), item_mlp], dim=-1)
        mlp_out = self.mlp(mlp_in)

        out = self.output(torch.cat([gmf_out, mlp_out], dim=-1))
        return out.squeeze(-1)
