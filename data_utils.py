"""
Data loading and preprocessing utilities.
"""

import os
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def load_dataset(data_path):
    """
    Load interaction data and split into train/valid/test sets.

    Args:
        data_path: Path to the dataset directory containing:
            - <name>.inter: interaction file with columns userID, itemID, x_label
            - image_feat.npy: pre-extracted image features
            - text_feat.npy: pre-extracted text features

    Returns:
        tuple: (train_df, valid_df, test_df, v_feat, t_feat,
                user2idx, item2idx, n_users, n_items)
    """
    inter_df = pd.read_csv(f'{data_path}/{os.path.basename(data_path)}.inter', sep='\t')

    train_df = inter_df[inter_df['x_label'] == 0].copy()
    valid_df = inter_df[inter_df['x_label'] == 1].copy()
    test_df = inter_df[inter_df['x_label'] == 2].copy()

    print(f'Train: {len(train_df)}, Valid: {len(valid_df)}, Test: {len(test_df)}')

    all_users = sorted(inter_df['userID'].unique())
    all_items = sorted(inter_df['itemID'].unique())

    user2idx = {u: i for i, u in enumerate(all_users)}
    item2idx = {i: j for j, i in enumerate(all_items)}

    n_users = len(user2idx)
    n_items = len(item2idx)
    print(f'Users: {n_users}, Items: {n_items}')

    for df in [train_df, valid_df, test_df]:
        df['user_idx'] = df['userID'].map(user2idx)
        df['item_idx'] = df['itemID'].map(item2idx)

    # Filter users with no training interactions (absolute cold-start).
    # This ensures every evaluated user has training history for context extraction.
    train_users = set(train_df['user_idx'].unique())
    valid_df = valid_df[valid_df['user_idx'].isin(train_users)].copy()
    test_df = test_df[test_df['user_idx'].isin(train_users)].copy()
    print(f'After filtering cold-start users - Valid: {len(valid_df)}, Test: {len(test_df)}')

    v_feat = np.load(f'{data_path}/image_feat.npy')
    t_feat = np.load(f'{data_path}/text_feat.npy')
    print(f'Image features: {v_feat.shape}, Text features: {t_feat.shape}')

    return (train_df, valid_df, test_df, v_feat, t_feat,
            user2idx, item2idx, n_users, n_items)


def build_user_history_dicts(train_df, valid_df, test_df, n_items):
    """
    Build lookup dictionaries for user histories and positive items.

    Returns:
        tuple: (user_history, user_train_dict, user_valid_pos, user_test_pos)
    """
    user_history = {}
    for uid, group in train_df.groupby('user_idx'):
        user_history[uid] = group['item_idx'].tolist()

    user_train_dict = {}
    for uid, group in train_df.groupby('user_idx'):
        user_train_dict[uid] = set(group['item_idx'].tolist())

    user_valid_pos = {}
    for uid, group in valid_df.groupby('user_idx'):
        user_valid_pos[uid] = set(group['item_idx'].tolist())

    user_test_pos = {}
    for uid, group in test_df.groupby('user_idx'):
        user_test_pos[uid] = set(group['item_idx'].tolist())

    return user_history, user_train_dict, user_valid_pos, user_test_pos


def compute_item_popularity(train_df, n_items):
    """
    Compute normalized item popularity scores from training interactions.

    Args:
        train_df: Training DataFrame with 'item_idx' column.
        n_items: Total number of items.

    Returns:
        torch.Tensor: Normalized popularity scores for each item.
    """
    item_popularity = np.zeros(n_items, dtype=np.float32)
    for item_idx, group in train_df.groupby('item_idx'):
        item_popularity[item_idx] = len(group)

    pop_weights = np.power(item_popularity + 1, 0.3)
    pop_weights = pop_weights / pop_weights.sum()
    item_pop_normalized = item_popularity / (item_popularity.max() + 1e-8)
    item_pop_tensor = torch.FloatTensor(item_pop_normalized)
    return item_pop_tensor


def build_normalized_adjacency(train_df, n_users, n_items, device):
    """
    Build the normalized user-item interaction adjacency matrix.

    The matrix has shape (n_users + n_items, n_users + n_items) and is
    symmetric-normalized: L = D^{-1/2} A D^{-1/2}.

    Returns:
        torch.sparse.Tensor: Sparse normalized adjacency matrix.
    """
    n_nodes = n_users + n_items
    row_indices = train_df['user_idx'].values.astype(int)
    col_indices = train_df['item_idx'].values.astype(int)
    data = np.ones(len(row_indices))

    inter_M = sp.coo_matrix((data, (row_indices, col_indices)), shape=(n_users, n_items))
    inter_M_t = inter_M.T.tocsr()

    A = sp.dok_matrix((n_nodes, n_nodes), dtype=np.float32)
    for i in range(len(row_indices)):
        A[row_indices[i], col_indices[i] + n_users] = 1.0
    for i in range(inter_M_t.shape[0]):
        row = inter_M_t.getrow(i)
        for j in row.indices:
            A[i + n_users, j] = 1.0

    sum_arr = (A > 0).sum(axis=1)
    sum_arr = np.array(sum_arr.flatten())[0] + 1e-7
    diag = np.power(sum_arr, -0.5)
    D = sp.diags(diag)
    L = D * A * D
    L = L.tocoo()

    row = torch.LongTensor(L.row)
    col = torch.LongTensor(L.col)
    data = torch.FloatTensor(L.data)
    norm_adj = torch.sparse_coo_tensor(
        torch.stack([row, col]), data, torch.Size((n_nodes, n_nodes))
    )
    return norm_adj.to(device)


def build_user_item_adj(train_df, n_users, n_items, device):
    """
    Build the normalized bipartite user-item matrix for multimodal propagation.

    Returns:
        torch.sparse.Tensor: Sparse matrix of shape (n_users, n_items).
    """
    user_item_data = []
    user_item_row = []
    user_item_col = []
    for _, row_data in train_df.iterrows():
        u = int(row_data['user_idx'])
        i = int(row_data['item_idx'])
        user_item_row.append(u)
        user_item_col.append(i)
        user_item_data.append(1.0)

    user_item_matrix = sp.csr_matrix(
        (user_item_data, (user_item_row, user_item_col)),
        shape=(n_users, n_items)
    )
    user_sum = np.array(user_item_matrix.sum(axis=1)).flatten() + 1e-7
    user_sum_inv = np.power(user_sum, -0.5)
    user_diag = sp.diags(user_sum_inv)
    item_sum = np.array(user_item_matrix.sum(axis=0)).flatten() + 1e-7
    item_sum_inv = np.power(item_sum, -0.5)
    item_diag = sp.diags(item_sum_inv)
    user_item_norm = user_diag @ user_item_matrix @ item_diag
    user_item_norm = user_item_norm.tocoo()

    user_item_adj = torch.sparse_coo_tensor(
        torch.stack([
            torch.LongTensor(user_item_norm.row),
            torch.LongTensor(user_item_norm.col)
        ]),
        torch.FloatTensor(user_item_norm.data),
        torch.Size((n_users, n_items))
    ).to(device)

    return user_item_adj
