"""
Core model definitions: LightGCN teacher and DDRec student.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LightGCNTeacher(nn.Module):
    """
    LightGCN-based teacher model for knowledge distillation.

    Uses a simple graph convolution encoder (CGE) without nonlinearities,
    aggregating information over multiple propagation layers. The teacher is
    pretrained on user-item interactions alone and provides CF-structure
    supervision to the student model.
    """
    def __init__(self, n_users, n_items, embed_dim=512, n_layers=3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embed_dim = embed_dim
        self.n_layers = n_layers

        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.item_embedding = nn.Embedding(n_items, embed_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)

    def cge(self, user_emb, item_emb, adj):
        """
        Collaborative Graph Embedding: propagates embeddings over the
        normalized user-item adjacency matrix.

        Args:
            user_emb: (n_users, embed_dim)
            item_emb: (n_items, embed_dim)
            adj: normalized adjacency (n_users + n_items, n_users + n_items)

        Returns:
            tuple: (user_embeddings, item_embeddings), each (n, embed_dim)
        """
        ego_embeddings = torch.cat((user_emb, item_emb), dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings.append(ego_embeddings)
        all_embeddings = torch.stack(all_embeddings, dim=1).mean(dim=1)
        return torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

    def forward(self, adj):
        user_emb, item_emb = self.cge(
            self.user_embedding.weight,
            self.item_embedding.weight,
            adj
        )
        return user_emb, item_emb


class DDRec(nn.Module):
    """
    DDRec student model with dynamic shared/private feature fusion.

    Architecture overview:
        - CGE (Collaborative Graph Encoder): standard LightGCN over user-item graph
          produces CF embeddings (user_emb_cf, item_emb_cf)

        - MGE (Multimodal Graph Encoder): modality-specific encoders (G=shared, S=private)
          with KNN graph propagation over image/text similarity graphs
          produces (item_v_g, item_t_g, item_v_s, item_t_s)

        - Gamma Gate: dynamically weights shared vs. private contributions based on
          user context, learned via a small MLP (gamma_gate)

        - Final embeddings = CF embedding + salience_weight * (gamma_g * G + gamma_s * S)
    """
    def __init__(self, n_users, n_items, v_feat_dim, t_feat_dim,
                 embed_dim=512, n_ui_layers=3, n_mm_layers=2,
                 dropout=0.1, img_weight=0.6, txt_weight=0.4,
                 use_gamma_gate=True, device='cuda'):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.embed_dim = embed_dim
        self.device = device
        self.n_ui_layers = n_ui_layers
        self.n_mm_layers = n_mm_layers
        self.dropout_rate = dropout
        self.img_weight = img_weight
        self.txt_weight = txt_weight
        self.use_gamma_gate = use_gamma_gate

        self.dropout = nn.Dropout(dropout)

        self.user_embedding = nn.Embedding(n_users, embed_dim)
        self.item_id_embedding = nn.Embedding(n_items, embed_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_id_embedding.weight)

        # Shared (G) modality encoders: project raw image/text features to shared space
        self.image_encoder_g = nn.Sequential(
            nn.Linear(v_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )
        self.text_encoder_g = nn.Sequential(
            nn.Linear(t_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

        # Private (S) modality encoders: project raw features to private space
        self.image_encoder_s = nn.Sequential(
            nn.Linear(v_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )
        self.text_encoder_s = nn.Sequential(
            nn.Linear(t_feat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(),
        )

        # Gamma gate: predicts fusion weights from context + item embeddings
        if use_gamma_gate:
            self.gamma_gate = nn.Sequential(
                nn.Linear(embed_dim * 4, embed_dim * 2),
                nn.ReLU(),
                nn.Linear(embed_dim * 2, 1),
                nn.Sigmoid()
            )
            # Initialize bias so initial gamma_g ≈ 0.3, forcing the model
            # to learn both shared and private pathways from the start
            nn.init.constant_(self.gamma_gate[-2].bias, np.log(0.3 / 0.7))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def mge_with_modality_dropout(self, v_feat, t_feat, training=True):
        """
        Multimodal Graph Encoder with modality dropout (training only).

        Encodes image/text features through both shared (G) and private (S)
        encoders, then normalizes all outputs.
        """
        E_v_g = self.image_encoder_g(v_feat)
        E_t_g = self.text_encoder_g(t_feat)
        E_v_s = self.image_encoder_s(v_feat)
        E_t_s = self.text_encoder_s(t_feat)

        E_v_g = F.normalize(E_v_g, dim=-1)
        E_t_g = F.normalize(E_t_g, dim=-1)
        E_v_s = F.normalize(E_v_s, dim=-1)
        E_t_s = F.normalize(E_t_s, dim=-1)

        return E_v_g, E_t_g, E_v_s, E_t_s

    def mge(self, v_feat, t_feat):
        """
        Multimodal Graph Encoder (inference mode, no modality dropout).
        """
        E_v_g = self.image_encoder_g(v_feat)
        E_t_g = self.text_encoder_g(t_feat)
        E_v_s = self.image_encoder_s(v_feat)
        E_t_s = self.text_encoder_s(t_feat)

        E_v_g = F.normalize(E_v_g, dim=-1)
        E_t_g = F.normalize(E_t_g, dim=-1)
        E_v_s = F.normalize(E_v_s, dim=-1)
        E_t_s = F.normalize(E_t_s, dim=-1)

        return E_v_g, E_t_g, E_v_s, E_t_s

    def cge(self, user_emb, item_emb, adj):
        """
        Collaborative Graph Encoder (same as LightGCN).
        Propagates embeddings over the normalized user-item adjacency matrix.
        """
        ego_embeddings = torch.cat((user_emb, item_emb), dim=0)
        all_embeddings = [ego_embeddings]
        for _ in range(self.n_ui_layers):
            side_embeddings = torch.sparse.mm(adj, ego_embeddings)
            ego_embeddings = side_embeddings
            all_embeddings.append(ego_embeddings)
        all_embeddings = torch.stack(all_embeddings, dim=1).mean(dim=1)
        return torch.split(all_embeddings, [self.n_users, self.n_items], dim=0)

    def extract_context(self, item_g, item_s, hist_items, time_decay=0.8):
        """
        Extract user context from historical interactions.

        Aggregates item embeddings from the history using exponential
        time decay, producing a weighted context vector for each modality.

        Args:
            item_g: item shared embeddings (n_items, embed_dim)
            item_s: item private embeddings (n_items, embed_dim)
            hist_items: list of item indices in interaction history
            time_decay: decay factor (more recent items have higher weight)

        Returns:
            tuple: (ctx_g, ctx_s), each (1, embed_dim)
        """
        hist = hist_items[-30:]
        if len(hist) == 0:
            return (torch.zeros(1, self.embed_dim, device=self.device),
                    torch.zeros(1, self.embed_dim, device=self.device))

        hist_t = torch.tensor(hist, dtype=torch.long, device=self.device)
        h_g = item_g[hist_t]
        h_s = item_s[hist_t]

        weights = torch.tensor(
            [time_decay ** (len(hist) - j - 1) for j in range(len(hist))],
            dtype=torch.float32, device=self.device
        )
        weights = weights / (weights.sum() + 1e-8)

        ctx_g = (h_g * weights.view(-1, 1)).sum(dim=0, keepdim=True)
        ctx_s = (h_s * weights.view(-1, 1)).sum(dim=0, keepdim=True)

        return ctx_g, ctx_s

    def dynamic_fusion(self, item_g, item_s, ctx_g, ctx_s, use_learnable_gate=False):
        """
        Dynamic feature fusion that combines shared (G) and private (S)
        item embeddings using a gamma gate learned from user context.

        The gate predicts gamma_g in [0, 1] controlling the contribution of
        each pathway:
            fused = gamma_g * item_g + (1 - gamma_g) * item_s

        When use_learnable_gate=False, falls back to a similarity-based
        unparameterized gate.

        Args:
            item_g: shared item embeddings (N, embed_dim)
            item_s: private item embeddings (N, embed_dim)
            ctx_g: shared context embeddings (N, embed_dim)
            ctx_s: private context embeddings (N, embed_dim)
            use_learnable_gate: whether to use the learned gamma_gate MLP

        Returns:
            tuple: (fused_embedding, match_g, match_s, detail_gamma)
        """
        if use_learnable_gate and self.use_gamma_gate:
            ctx_g_expanded = ctx_g.expand_as(item_g)
            ctx_s_expanded = ctx_s.expand_as(item_s)

            ctx_concat = torch.cat([ctx_g_expanded, ctx_s_expanded], dim=-1)
            item_concat = torch.cat([item_g, item_s], dim=-1)
            gate_input = torch.cat([ctx_concat, item_concat], dim=-1)

            gamma_g = self.gamma_gate(gate_input)
            gamma_s = 1.0 - gamma_g

            item_dynamic = gamma_g * item_g + gamma_s * item_s

            match_g = gamma_g.squeeze(-1)
            match_s = gamma_s.squeeze(-1)
            detail_gamma = gamma_s.squeeze(-1)
        else:
            item_g_n = F.normalize(item_g, dim=-1)
            item_s_n = F.normalize(item_s, dim=-1)
            ctx_g_n = F.normalize(ctx_g, dim=-1)
            ctx_s_n = F.normalize(ctx_s, dim=-1)

            match_g = (ctx_g_n * item_g_n).sum(dim=-1)
            match_s = (ctx_s_n * item_s_n).sum(dim=-1)
            detail_gamma = torch.sigmoid(match_s)

            item_dynamic = (1 - detail_gamma.unsqueeze(-1)) * item_g + \
                            detail_gamma.unsqueeze(-1) * item_s

        return item_dynamic, match_g, match_s, detail_gamma

    def forward(self, user_ids, pos_items, neg_items,
                user_item_adj, v_feat, t_feat, adj_v, adj_t, norm_adj,
                hist_items_list=None, time_decay=0.8, lambda_salience=0.8,
                training=True):
        """
        Full forward pass producing embeddings for all loss computations.

        Args:
            user_ids, pos_items, neg_items: interaction indices
            user_item_adj: bipartite user-item matrix
            v_feat, t_feat: raw image/text features
            adj_v, adj_t: KNN graphs for image/text modalities
            norm_adj: normalized user-item adjacency matrix
            hist_items_list: per-user history item indices
            time_decay: decay factor for context extraction
            lambda_salience: weight for multimodal feature integration
            training: whether in training mode (affects dropout)

        Returns:
            A large tuple of intermediate embeddings for computing
            BPR, alignment, orthogonality, context matching, SSL, and KD losses.
        """
        # Step 1: CF embeddings via LightGCN over user-item graph
        user_emb_cf, item_emb_cf = self.cge(
            self.user_embedding.weight, self.item_id_embedding.weight, norm_adj)

        # Step 2: Multimodal embeddings via MGE (with optional modality dropout)
        item_v_g, item_t_g, item_v_s, item_t_s = self.mge_with_modality_dropout(
            v_feat, t_feat, training)

        # Step 3: Propagate multimodal embeddings over KNN graphs (MGE layers)
        for _ in range(self.n_mm_layers):
            item_v_g = torch.sparse.mm(adj_v, item_v_g)
            item_t_g = torch.sparse.mm(adj_t, item_t_g)

        # Step 4: Aggregate item multimodal embeddings to user representations
        user_v_g = torch.sparse.mm(user_item_adj, item_v_g)
        user_t_g = torch.sparse.mm(user_item_adj, item_t_g)
        user_v_s = torch.sparse.mm(user_item_adj, item_v_s)
        user_t_s = torch.sparse.mm(user_item_adj, item_t_s)

        # Step 5: Fuse image/text into shared (G) and private (S) representations
        item_g = self.img_weight * item_v_g + self.txt_weight * item_t_g
        item_s = item_v_s + item_t_s
        user_g = self.img_weight * user_v_g + self.txt_weight * user_t_g
        user_s = user_v_s + user_t_s

        # Step 6: Extract user context from interaction history
        if hist_items_list is not None and len(hist_items_list) > 0:
            ctx_g_list = []
            ctx_s_list = []
            for hist in hist_items_list:
                cg, cs = self.extract_context(item_g, item_s, hist, time_decay)
                ctx_g_list.append(cg)
                ctx_s_list.append(cs)
            ctx_g = torch.cat(ctx_g_list, dim=0)
            ctx_s = torch.cat(ctx_s_list, dim=0)
        else:
            ctx_g = torch.zeros(len(user_ids), self.embed_dim, device=self.device)
            ctx_s = torch.zeros(len(user_ids), self.embed_dim, device=self.device)

        # Step 7: Dynamic fusion for positive and negative items
        pos_g = item_g[pos_items]
        pos_s = item_s[pos_items]
        neg_g = item_g[neg_items]
        neg_s = item_s[neg_items]

        pos_dynamic, _, _, detail_gamma = self.dynamic_fusion(
            pos_g, pos_s, ctx_g, ctx_s, use_learnable_gate=True)
        neg_dynamic_list = []
        for i in range(neg_g.shape[1]):
            ng = neg_g[:, i, :]
            ns = neg_s[:, i, :]
            nd, _, _, _ = self.dynamic_fusion(ng, ns, ctx_g, ctx_s, use_learnable_gate=True)
            neg_dynamic_list.append(nd)
        neg_dynamic = torch.stack(neg_dynamic_list, dim=1)

        # Step 8: CF embeddings with dropout during training
        user_emb = user_emb_cf[user_ids]
        pos_item_emb = item_emb_cf[pos_items]
        neg_item_emb = item_emb_cf[neg_items]

        if training and self.dropout_rate > 0:
            user_emb = self.dropout(user_emb)
            pos_item_emb = self.dropout(pos_item_emb)
            neg_item_emb = self.dropout(neg_item_emb)

        user_g_batch = user_g[user_ids]
        user_s_batch = user_s[user_ids]

        # Step 9: Final embeddings = CF + salience * dynamic multimodal features
        user_final = user_emb + lambda_salience * ((user_g_batch / 2 + user_s_batch) / 3)
        pos_final = pos_item_emb + lambda_salience * pos_dynamic
        neg_final = neg_item_emb + lambda_salience * neg_dynamic

        return (user_final, pos_final, neg_final,
                item_v_g, item_t_g, item_v_s, item_t_s,
                user_g_batch, user_s_batch,
                ctx_g, ctx_s,
                pos_g, pos_s,
                neg_g, neg_s,
                user_emb_cf, item_emb_cf,
                detail_gamma,
                user_g, item_g, user_s, item_s,
                user_emb, pos_item_emb)
