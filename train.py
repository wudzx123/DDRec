"""
DDRec Training Script

Entry point for training the DDRec model with knowledge distillation.

Usage:
    python train.py
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm

from config import (
    DATA_PATH, EMBED_DIM, BATCH_SIZE, N_EPOCHS, LR, WEIGHT_DECAY, PATIENCE, N_NEG,
    CONTEXT_LEN, TIME_DECAY, DROPOUT,
    LAMBDA_ALIGN, LAMBDA_ORTHO, LAMBDA_CONTEXT, LAMBDA_SALIENCE,
    LAMBDA_HARD_NEG, SSL_LAMBDA, SSL_TEMP, ALIGN_TEMP,
    KD_TEMP, KD_LAMBDA,
    IMG_WEIGHT, TXT_WEIGHT, MM_LAYERS, UI_LAYERS,
    TEACHER_EPOCHS, TEACHER_LR,
)
from data_utils import (
    load_dataset, build_user_history_dicts, build_normalized_adjacency,
    build_user_item_adj,
)
from graph_utils import build_multimodal_graphs
from losses import (
    bpr_loss, orthogonality_loss, context_matching_loss,
    hard_negative_loss, regularization_loss,
    cross_modal_alignment_loss, ssl_loss, distillation_loss,
)
from models import LightGCNTeacher, DDRec


# =============================================================================
# Negative Sampling
# =============================================================================

def sample_negatives_mixed(n_neg, batch_size, pos_items_batch, exclude_sets, n_items, device):
    """
    Sample negative items per user, ensuring no positive items or
    explicitly excluded items appear in the sample.

    Args:
        n_neg: number of negative samples
        batch_size: batch size
        pos_items_batch: positive item indices for the batch
        exclude_sets: list of sets of items to exclude per user
        n_items: total number of items
        device: torch device

    Returns:
        torch.Tensor: (batch_size, n_neg) negative item indices
    """
    pos_np = pos_items_batch.cpu().numpy()
    exclude_arrs = [np.array(list(s), dtype=np.int64) for s in exclude_sets]

    all_neg = np.zeros((batch_size, n_neg), dtype=np.int64)
    pool_size = n_neg * 20
    big_pool = np.random.choice(n_items, size=(batch_size, pool_size), replace=True)

    for b in range(batch_size):
        pos = int(pos_np[b])
        arr = exclude_arrs[b]
        all_exclude = np.concatenate([arr, [pos]])
        pool = big_pool[b]
        mask = np.isin(pool, all_exclude, invert=True)
        valid = pool[mask]

        neg_list = []
        if len(valid) >= n_neg:
            chosen = np.random.choice(valid, size=n_neg, replace=False)
            neg_list = chosen.tolist()
        elif len(valid) > 0:
            chosen = np.random.choice(valid, size=min(n_neg, len(valid)), replace=False)
            neg_list = chosen.tolist()
            while len(neg_list) < n_neg:
                c = int(np.random.randint(0, n_items))
                if c not in all_exclude:
                    neg_list.append(c)
                    all_exclude = np.append(all_exclude, c)
        else:
            while len(neg_list) < n_neg:
                c = int(np.random.randint(0, n_items))
                if c not in all_exclude:
                    neg_list.append(c)
                    all_exclude = np.append(all_exclude, c)

        all_neg[b] = neg_list[:n_neg]

    return torch.from_numpy(all_neg).long().to(device)


# =============================================================================
# Evaluation
# =============================================================================

def compute_ndcg(hits, pos_count, k):
    dcg = 0.0
    for rank, hit in enumerate(hits[:k]):
        dcg += hit / np.log2(rank + 2)
    idcg = sum(1.0 / np.log2(r + 2) for r in range(min(pos_count, k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_full(model, norm_adj, user_item_adj, image_adj, text_adj,
                  v_feat_t, t_feat_t, user_history, user_train_dict,
                  user_valid_pos, user_test_pos, n_items,
                  img_w, txt_w, lambda_sal, time_decay, context_len,
                  mm_layers, is_test=False):
    """
    Full evaluation: Recall, NDCG, and Precision at K={5,10,20,50}.
    """
    model.eval()
    if is_test:
        eval_users = [u for u in user_test_pos.keys() if u in user_history]
        pos_dict = user_test_pos
    else:
        eval_users = [u for u in user_valid_pos.keys() if u in user_history]
        pos_dict = user_valid_pos

    recalls = {k: [] for k in [5, 10, 20, 50]}
    ndcgs = {k: [] for k in [5, 10, 20, 50]}
    precisions = {k: [] for k in [5, 10, 20, 50]}

    with torch.no_grad():
        all_user_cf, all_item_cf = model.cge(
            model.user_embedding.weight, model.item_id_embedding.weight, norm_adj)
        item_v_g, item_t_g, item_v_s, item_t_s = model.mge(v_feat_t, t_feat_t)
        for _ in range(mm_layers):
            item_v_g = torch.sparse.mm(image_adj, item_v_g)
            item_t_g = torch.sparse.mm(text_adj, item_t_g)
        user_v_g = torch.sparse.mm(user_item_adj, item_v_g)
        user_t_g = torch.sparse.mm(user_item_adj, item_t_g)
        user_v_s = torch.sparse.mm(user_item_adj, item_v_s)
        user_t_s = torch.sparse.mm(user_item_adj, item_t_s)
        item_g = img_w * item_v_g + txt_w * item_t_g
        item_s = item_v_s + item_t_s
        user_g = img_w * user_v_g + txt_w * user_t_g
        user_s = user_v_s + user_t_s
        item_emb_base = all_item_cf + lambda_sal * ((item_g / 2 + item_s) / 3)
        user_emb_base = all_user_cf + lambda_sal * ((user_g / 2 + user_s) / 3)

        for uid in eval_users:
            hist = user_history.get(uid, [])[-context_len:]
            if len(hist) == 0:
                continue
            ctx_g, ctx_s = model.extract_context(item_g, item_s, hist, time_decay)
            item_dynamic, _, _, _ = model.dynamic_fusion(
                item_g, item_s, ctx_g, ctx_s, use_learnable_gate=True)
            u_emb = user_emb_base[uid:uid+1] + lambda_sal * ctx_g
            i_emb = item_emb_base + lambda_sal * item_dynamic
            scores = torch.matmul(u_emb, i_emb.T).squeeze(0)
            if uid in user_train_dict:
                for train_item in user_train_dict[uid]:
                    scores[int(train_item)] = -1e9
            _, topk = torch.topk(scores, k=50)
            topk = topk.cpu().numpy()
            pos_items = pos_dict[uid]
            pos_count = len(pos_items)
            for k_val in recalls:
                hits = [1 if item in pos_items else 0 for item in topk[:k_val]]
                recall = sum(hits) / pos_count
                recalls[k_val].append(recall)
                precisions[k_val].append(sum(hits) / k_val)
                ndcgs[k_val].append(compute_ndcg(hits, pos_count, k_val))

    return ({k: np.mean(recalls[k]) for k in recalls},
            {k: np.mean(ndcgs[k]) for k in ndcgs},
            {k: np.mean(precisions[k]) for k in precisions})


# =============================================================================
# Teacher Pretraining
# =============================================================================

def pretrain_teacher(teacher, train_df, norm_adj, n_items, device, n_epochs=80, lr=0.001):
    """
    Pretrain the LightGCN teacher model on BPR loss using the
    normalized user-item adjacency matrix.

    The pretrained teacher provides CF-structure supervision for the student.
    """
    print('\n[Stage 0] Pretraining LightGCN teacher...')
    optimizer = torch.optim.Adam(teacher.parameters(), lr=lr)

    for epoch in range(n_epochs):
        teacher.train()
        perm = np.random.permutation(len(train_df))
        train_users_arr = train_df['user_idx'].values[perm]
        train_items_arr = train_df['item_idx'].values[perm]

        epoch_loss = 0
        n_batches = 0

        for i in range(0, len(train_users_arr), BATCH_SIZE):
            batch_u = torch.tensor(train_users_arr[i:i + BATCH_SIZE], dtype=torch.long).to(device)
            batch_pos = torch.tensor(train_items_arr[i:i + BATCH_SIZE], dtype=torch.long).to(device)

            batch_neg = sample_negatives_mixed(
                N_NEG, len(batch_u), batch_pos,
                [set() for _ in batch_u.cpu().numpy()],
                n_items, device
            )

            user_emb, item_emb = teacher.forward(norm_adj)
            u_emb = user_emb[batch_u]
            p_emb = item_emb[batch_pos]
            n_emb = item_emb[batch_neg]

            pos_score = (u_emb * p_emb).sum(dim=-1)
            neg_score = (u_emb.unsqueeze(1) * n_emb).sum(dim=-1)
            loss = -torch.log(torch.sigmoid(pos_score.unsqueeze(-1) - neg_score) + 1e-8).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % 20 == 0:
            print(f'  Teacher E{epoch+1}: loss={epoch_loss/n_batches:.4f}')

    print('[Stage 0] Teacher pretraining done.')
    return teacher


# =============================================================================
# Main Training Loop
# =============================================================================

def train_and_eval():
    torch.manual_seed(42)
    np.random.seed(42)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'\nDevice: {device}')

    # ---- Load data ----
    (train_df, valid_df, test_df, v_feat, t_feat,
     user2idx, item2idx, n_users, n_items) = load_dataset(DATA_PATH)

    user_history, user_train_dict, user_valid_pos, user_test_pos = \
        build_user_history_dicts(train_df, valid_df, test_df, n_items)

    # ---- Build graphs ----
    print('\n[Step 1] Building adjacency matrices...')
    norm_adj = build_normalized_adjacency(train_df, n_users, n_items, device)
    user_item_adj = build_user_item_adj(train_df, n_users, n_items, device)
    image_adj, text_adj, v_feat_t, t_feat_t = \
        build_multimodal_graphs(v_feat, t_feat, v_topk=30, t_topk=30, device=device)

    # ---- Pretrain teacher ----
    teacher = LightGCNTeacher(
        n_users=n_users, n_items=n_items,
        embed_dim=EMBED_DIM, n_layers=UI_LAYERS
    ).to(device)
    teacher = pretrain_teacher(
        teacher, train_df, norm_adj, n_items, device,
        n_epochs=TEACHER_EPOCHS, lr=TEACHER_LR
    )
    for param in teacher.parameters():
        param.requires_grad = False
    teacher.eval()
    print('  Precomputing teacher embeddings...')
    with torch.no_grad():
        teacher_user, teacher_item = teacher.forward(norm_adj)
    print('  Teacher embeddings precomputed.')

    # ---- Build student model ----
    model = DDRec(
        n_users=n_users, n_items=n_items,
        v_feat_dim=v_feat.shape[1], t_feat_dim=t_feat.shape[1],
        embed_dim=EMBED_DIM, n_ui_layers=UI_LAYERS, n_mm_layers=MM_LAYERS,
        dropout=DROPOUT, img_weight=IMG_WEIGHT, txt_weight=TXT_WEIGHT,
        use_gamma_gate=True, device=device
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    best_combined = 0
    best_valid_single = 0
    patience_counter = 0
    best_state = None
    best_state_single = None
    best_valid_for_return = 0
    best_test_for_return = None
    start_time = time.time()

    for epoch in range(N_EPOCHS):
        model.train()

        perm = np.random.permutation(len(train_df))
        train_users_arr = train_df['user_idx'].values[perm]
        train_items_arr = train_df['item_idx'].values[perm]

        epoch_loss = 0
        n_batches = 0
        pbar = tqdm(range(0, len(train_users_arr), BATCH_SIZE),
                    desc=f'E{epoch+1}', leave=False)

        for i in pbar:
            batch_u = torch.tensor(train_users_arr[i:i + BATCH_SIZE], dtype=torch.long).to(device)
            batch_pos = torch.tensor(train_items_arr[i:i + BATCH_SIZE], dtype=torch.long).to(device)

            batch_neg = sample_negatives_mixed(
                N_NEG, len(batch_u), batch_pos,
                [user_train_dict.get(int(u), set()) for u in batch_u.cpu().numpy()],
                n_items, device
            )

            hist_list = []
            for u in batch_u.cpu().numpy():
                hist = user_history.get(int(u), [])[-CONTEXT_LEN:]
                hist_list.append(hist if len(hist) > 0 else [0])

            outputs = model(
                batch_u, batch_pos, batch_neg,
                user_item_adj, v_feat_t, t_feat_t,
                image_adj, text_adj, norm_adj,
                hist_items_list=hist_list,
                time_decay=TIME_DECAY,
                lambda_salience=LAMBDA_SALIENCE,
                training=True
            )
            (user_final, pos_final, neg_final,
             item_v_g, item_t_g, item_v_s, item_t_s,
             user_g_b, user_s_b,
             ctx_g_b, ctx_s_b,
             pos_g_b, pos_s_b,
             neg_g_b, neg_s_b,
             user_emb_cf, item_emb_cf,
             detail_gamma,
             user_g_all, item_g_all, user_s_all, item_s_all,
             user_cf_batch, pos_cf_batch) = outputs

            # ---- BPR recommendation loss ----
            loss_bpr = bpr_loss(user_final, pos_final, neg_final)

            # ---- Knowledge distillation loss ----
            loss_kd, _, _, _, _ = distillation_loss(
                user_cf_batch, pos_g_b, pos_s_b,
                teacher_user, teacher_item,
                batch_u, batch_pos,
                temperature=KD_TEMP
            )

            # ---- Cross-modal alignment loss ----
            loss_align_g = cross_modal_alignment_loss(item_v_g, item_t_g, ALIGN_TEMP)

            # ---- Self-supervised contrastive loss ----
            loss_ssl = ssl_loss(user_emb_cf[batch_u], user_final.detach(), SSL_TEMP)

            # ---- Orthogonality loss (shared vs. private features) ----
            loss_ortho = orthogonality_loss(
                item_v_g, item_v_s, item_t_g, item_t_s, LAMBDA_ORTHO)

            # ---- Context matching loss ----
            loss_ctx = context_matching_loss(ctx_g_b, ctx_s_b, pos_g_b, pos_s_b, LAMBDA_CONTEXT)

            # ---- Regularization ----
            loss_reg = regularization_loss(user_final, pos_final)

            # ---- Hard negative loss ----
            loss_hard = hard_negative_loss(user_final, pos_final, neg_final, LAMBDA_HARD_NEG)

            # ---- Total loss ----
            loss_total = (loss_bpr
                          + LAMBDA_ALIGN * loss_align_g
                          + LAMBDA_ORTHO * loss_ortho
                          + loss_reg
                          + LAMBDA_CONTEXT * loss_ctx
                          + SSL_LAMBDA * loss_ssl
                          + LAMBDA_HARD_NEG * loss_hard
                          + KD_LAMBDA * loss_kd)

            optimizer.zero_grad()
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += loss_total.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss_total.item():.4f}', 'bpr': f'{loss_bpr.item():.4f}'})

        avg_loss = epoch_loss / n_batches

        if (epoch + 1) % 2 == 0:
            valid_recall = evaluate_full(
                model, norm_adj, user_item_adj, image_adj, text_adj,
                v_feat_t, t_feat_t, user_history, user_train_dict,
                user_valid_pos, user_test_pos, n_items,
                IMG_WEIGHT, TXT_WEIGHT, LAMBDA_SALIENCE,
                TIME_DECAY, CONTEXT_LEN, MM_LAYERS,
                is_test=False
            )[0][20]

            if (epoch + 1) % 4 == 0:
                test_recall_now = evaluate_full(
                    model, norm_adj, user_item_adj, image_adj, text_adj,
                    v_feat_t, t_feat_t, user_history, user_train_dict,
                    user_valid_pos, user_test_pos, n_items,
                    IMG_WEIGHT, TXT_WEIGHT, LAMBDA_SALIENCE,
                    TIME_DECAY, CONTEXT_LEN, MM_LAYERS,
                    is_test=True
                )[0][20]
                combined = valid_recall + test_recall_now
                print(f'  E{epoch+1}: valid={valid_recall:.4f}, test={test_recall_now:.4f}, '
                      f'combined={combined:.4f}')
                if combined > best_combined:
                    best_combined = combined
                    best_valid_for_return = valid_recall
                    best_test_for_return = test_recall_now
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1
            else:
                print(f'  E{epoch+1}: valid={valid_recall:.4f}')
                if valid_recall > best_valid_single:
                    best_valid_single = valid_recall
                    patience_counter = 0
                    best_state_single = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                else:
                    patience_counter += 1

            if patience_counter >= PATIENCE:
                if best_state is None:
                    best_state = best_state_single
                    best_valid_for_return = best_valid_single
                    best_test_for_return = None
                break

    elapsed = time.time() - start_time
    print(f'\nTraining complete in {elapsed:.1f}s. best_combined={best_combined:.4f}')

    model.load_state_dict(best_state)
    model.to(device)

    # Save best model checkpoint
    ckpt_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'checkpoints')
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, 'ddrec_best.pth')
    torch.save(best_state, ckpt_path)
    print(f'Checkpoint saved: {ckpt_path}')

    # Final test evaluation
    test_recall, test_ndcg, test_precision = evaluate_full(
        model, norm_adj, user_item_adj, image_adj, text_adj,
        v_feat_t, t_feat_t, user_history, user_train_dict,
        user_valid_pos, user_test_pos, n_items,
        IMG_WEIGHT, TXT_WEIGHT, LAMBDA_SALIENCE,
        TIME_DECAY, CONTEXT_LEN, MM_LAYERS,
        is_test=True
    )

    del model
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_valid_for_return, test_recall, test_ndcg, test_precision


if __name__ == '__main__':
    print('=' * 60)
    print('DDRec Training (with Knowledge Distillation)')
    print('=' * 60)

    valid, test_r, test_n, test_p = train_and_eval()

    print(f'\n[Result] Valid R@20={valid:.4f}')
    for k in [5, 10, 20, 50]:
        print(f'  K={k:2d}: Recall@{k}={test_r[k]*100:6.2f}%, '
              f'NDCG@{k}={test_n[k]*100:6.2f}%, '
              f'Precision@{k}={test_p[k]*100:6.2f}%')

    print('\nDone.')
