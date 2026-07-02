"""
Loss functions for DDRec training.
Includes BPR recommendation loss, orthogonality loss, context matching loss,
hard negative sampling loss, cross-modal alignment, and knowledge distillation.
"""

import torch
import torch.nn.functional as F


def bpr_loss(user_emb, pos_emb, neg_emb):
    """
    Bayesian Personalized Ranking (BPR) loss for recommendation.

    Maximizes the margin between positive and negative item scores.

    Args:
        user_emb: user embeddings (batch_size, embed_dim)
        pos_emb: positive item embeddings (batch_size, embed_dim)
        neg_emb: negative item embeddings (batch_size, n_neg, embed_dim)

    Returns:
        Scalar BPR loss (mean).
    """
    pos_scores = (user_emb * pos_emb).sum(dim=-1, keepdim=True)
    neg_scores = torch.matmul(user_emb, neg_emb.transpose(-2, -1))
    loss = -torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8).mean()
    return loss


def orthogonality_loss(item_v_g, item_v_s, item_t_g, item_t_s, lambda_ortho):
    """
    Orthogonality loss that encourages shared (G) and private (S) modality
    features to be linearly independent, preventing feature collapse.

    Penalizes high cosine similarity between each shared-private pair.

    Args:
        item_v_g, item_v_s: image shared and private embeddings
        item_t_g, item_t_s: text shared and private embeddings
        lambda_ortho: weight coefficient

    Returns:
        Weighted orthogonality loss.
    """
    loss = (
        F.cosine_similarity(item_v_g, item_v_s, dim=-1).mean() +
        F.cosine_similarity(item_t_g, item_t_s, dim=-1).mean()
    )
    return lambda_ortho * loss


def context_matching_loss(ctx_g, ctx_s, pos_g, pos_s, lambda_context):
    """
    Context matching loss that encourages user's historical preference context
    to be predictive of the shared/private features of the next positive item.

    Each half of the batch is used for one modality:
        - First half: ctx_s vs pos_s (text-private alignment)
        - Second half: ctx_g vs pos_g (image-shared alignment)

    Args:
        ctx_g, ctx_s: aggregated context embeddings for shared/private features
        pos_g, pos_s: positive item embeddings for shared/private features
        lambda_context: weight coefficient

    Returns:
        Weighted context matching loss.
    """
    batch_size_actual = len(ctx_g)
    split = batch_size_actual // 2
    loss = (
        -F.cosine_similarity(ctx_s[:split], pos_s[:split], dim=-1).mean()
        - F.cosine_similarity(ctx_g[split:], pos_g[split:], dim=-1).mean()
    )
    return loss / 2 * lambda_context


def hard_negative_loss(user_emb, pos_emb, neg_emb, lambda_hard_neg):
    """
    Hard negative sampling loss that focuses on the hardest (most confusing)
    negative sample per user.

    Encourages the model to push down the score of the most similar negative item.

    Args:
        user_emb: user embeddings (batch_size, embed_dim)
        pos_emb: positive item embeddings (batch_size, embed_dim)
        neg_emb: negative item embeddings (batch_size, n_neg, embed_dim)
        lambda_hard_neg: weight coefficient

    Returns:
        Weighted hard negative loss.
    """
    pos_sim = (user_emb * pos_emb).sum(dim=-1)
    hardest_neg_scores = (user_emb.unsqueeze(1) * neg_emb).sum(dim=-1)
    hard_neg_sim, _ = hardest_neg_scores.max(dim=1)
    loss = F.relu(1.0 - pos_sim + hard_neg_sim).mean()
    return lambda_hard_neg * loss


def regularization_loss(user_emb, pos_emb):
    """
    L2 regularization on embeddings to prevent overly large weight values.

    Args:
        user_emb: user embeddings
        pos_emb: positive item embeddings

    Returns:
        Scalar L2 regularization loss.
    """
    return 1e-5 * (user_emb ** 2).mean() + 1e-5 * (pos_emb ** 2).mean()


def cross_modal_alignment_loss(E_v_g, E_t_g, temperature=0.1):
    """
    Cross-modal alignment loss that brings image-shared and text-shared
    embeddings closer in the representation space.

    Uses a symmetric contrastive objective where each item's image view
    should predict its text view (and vice versa).

    Args:
        E_v_g: image shared embeddings (n_items, embed_dim)
        E_t_g: text shared embeddings (n_items, embed_dim)
        temperature: softmax temperature for contrastive loss

    Returns:
        Scalar alignment loss.
    """
    E_v_n = F.normalize(E_v_g, dim=-1)
    E_t_n = F.normalize(E_t_g, dim=-1)
    sim = torch.matmul(E_v_n, E_t_n.T) / temperature
    labels = torch.arange(sim.shape[0], device=E_v_g.device)
    loss = F.cross_entropy(sim, labels)
    return loss


def ssl_loss(z1, z2, temperature=0.5):
    """
    Self-supervised contrastive loss between CF embeddings and
    final fused embeddings.

    Args:
        z1: embeddings from collaborative filtering (batch_size, embed_dim)
        z2: embeddings from multimodal fusion (batch_size, embed_dim)
        temperature: softmax temperature

    Returns:
        Scalar SSL loss.
    """
    batch_size = z1.shape[0]
    z1 = F.normalize(z1, dim=-1)
    z2 = F.normalize(z2, dim=-1)
    sim = torch.matmul(z1, z2.T) / temperature
    labels = torch.arange(batch_size, device=z1.device)
    loss = F.cross_entropy(sim, labels)
    return loss


def distillation_loss(student_cf, student_g, student_s,
                      teacher_cf, teacher_item,
                      user_ids, pos_items,
                      temperature=2.0):
    """
    Knowledge distillation loss that transfers structural knowledge from
    a pretrained LightGCN teacher to the student model.

    Components:
        1. CF alignment: student CF embeddings mimic teacher CF embeddings
        2. Shared G alignment: student's shared features align with teacher CF
        3. Item G alignment: student's item shared features align with teacher items
        4. Private S orthogonality: student's private features stay orthogonal to teacher

    Args:
        student_cf: student CF embeddings for users in batch
        student_g: student shared features for positive items in batch
        student_s: student private features for positive items in batch
        teacher_cf: full teacher user embeddings
        teacher_item: full teacher item embeddings
        user_ids: batch user indices
        pos_items: batch positive item indices
        temperature: scaling factor for cosine-based components

    Returns:
        tuple: (total_loss, loss_cf_align, loss_g_align, loss_item_align, loss_ortho)
    """
    t_cf = teacher_cf[user_ids]
    t_i = teacher_item[pos_items]

    loss_cf_align = F.mse_loss(student_cf, t_cf)

    student_g_n = F.normalize(student_g, dim=-1)
    t_cf_n = F.normalize(t_cf, dim=-1)
    loss_g_align = 2.0 - (student_g_n * t_cf_n).sum(dim=-1).mean()

    student_s_n = F.normalize(student_s, dim=-1)
    loss_private_ortho = -(student_s_n * t_cf_n).sum(dim=-1).mean()

    student_i_n = F.normalize(student_g, dim=-1)
    t_i_n = F.normalize(t_i, dim=-1)
    loss_item_align = 2.0 - (student_i_n * t_i_n).sum(dim=-1).mean()

    loss_total = (loss_cf_align + 0.5 * loss_g_align
                  + loss_item_align + 0.1 * loss_private_ortho)

    return loss_total, loss_cf_align, loss_g_align, loss_item_align, loss_private_ortho
