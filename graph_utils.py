"""
Graph construction utilities: similarity matrices, KNN graphs, and
normalized Laplacian matrices for multimodal feature propagation.
"""

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F


def compute_similarity_matrix(features):
    """
    Compute cosine similarity matrix for a set of feature vectors.

    Args:
        features: numpy array of shape (n_items, feature_dim)

    Returns:
        numpy array of shape (n_items, n_items)
    """
    features_norm = F.normalize(torch.FloatTensor(features), dim=-1)
    sim = torch.mm(features_norm, features_norm.T)
    return sim.numpy()


def build_knn_graph(sim_matrix, topk=20):
    """
    Build a symmetric KNN graph from a similarity matrix.

    Args:
        sim_matrix: (n_items, n_items) similarity matrix
        topk: number of nearest neighbors to retain per item

    Returns:
        numpy array: symmetric KNN similarity matrix
    """
    knn_sim = np.zeros_like(sim_matrix)
    for i in range(sim_matrix.shape[0]):
        topk_idx = np.argsort(sim_matrix[i])[-topk:]
        knn_sim[i, topk_idx] = sim_matrix[i, topk_idx]
    knn_sim = (knn_sim + knn_sim.T) / 2
    return knn_sim


def normalize_laplacian(adj):
    """
    Normalize an adjacency matrix using symmetric normalization: L = D^{-1/2} A D^{-1/2}.

    Args:
        adj: numpy dense adjacency matrix of shape (n, n)

    Returns:
        scipy sparse matrix: normalized Laplacian
    """
    rowsum = adj.sum(axis=-1)
    d_inv_sqrt = np.power(rowsum, -0.5)
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = np.diagflat(d_inv_sqrt)
    return d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt


def build_multimodal_graphs(v_feat, t_feat, v_topk=30, t_topk=30, device='cuda'):
    """
    Build normalized KNN graphs for image and text modalities.

    Args:
        v_feat: image feature numpy array (n_items, v_dim)
        t_feat: text feature numpy array (n_items, t_dim)
        v_topk: number of neighbors for image KNN graph
        t_topk: number of neighbors for text KNN graph
        device: torch device

    Returns:
        tuple: (image_adj, text_adj, v_feat_tensor, t_feat_tensor)
    """
    print('\n[Step 2] Building item KNN graphs...')
    image_sim = compute_similarity_matrix(v_feat)
    image_knn = build_knn_graph(image_sim, topk=v_topk)
    image_adj = normalize_laplacian(image_knn)
    image_adj = torch.FloatTensor(image_adj).to_sparse().to(device)

    text_sim = compute_similarity_matrix(t_feat)
    text_knn = build_knn_graph(text_sim, topk=t_topk)
    text_adj = normalize_laplacian(text_knn)
    text_adj = torch.FloatTensor(text_adj).to_sparse().to(device)

    v_feat_t = torch.FloatTensor(v_feat).to(device)
    t_feat_t = torch.FloatTensor(t_feat).to(device)

    return image_adj, text_adj, v_feat_t, t_feat_t
