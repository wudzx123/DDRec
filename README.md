# DDRec

Dual-modality Graph Recommender with Dynamic Feature Fusion and Knowledge Distillation.

## Overview

DDRec is a multimodal recommendation model that jointly learns collaborative filtering (CF) signals from user-item interactions and semantic representations from image and text modalities. The key innovation is a **gamma gate** mechanism that dynamically balances shared (common across modalities) and private (modality-specific) feature contributions based on user context.

## Architecture

```
User-Item Graph (LightGCN)
    └── CF Embeddings (user_emb_cf, item_emb_cf)

Multimodal Graph Encoder (MGE)
    ├── Shared encoder G: image + text → shared representation
    └── Private encoder S: image + text → private representation
    └── KNN propagation over image/text similarity graphs

Gamma Gate (dynamic fusion)
    └── Context-aware weighting: γ_g·G + (1-γ_g)·S

Final = CF + λ_salience · (γ_g·G + (1-γ_g)·S)
```

### Components

- **CGE** (Collaborative Graph Encoder): LightGCN over user-item interaction graph
- **MGE** (Multimodal Graph Encoder): Dual-pathway (shared + private) modality encoders with KNN graph propagation
- **Gamma Gate**: Learns to weight shared vs. private contributions from user context
- **Knowledge Distillation**: Pretrained LightGCN teacher provides CF-structure supervision to the student

## Training Losses

| Loss | Weight | Purpose |
|------|--------|---------|
| BPR | 1.0 | Recommendation ranking |
| Cross-modal Alignment | 0.05 | Align image/text shared representations |
| Orthogonality | 0.005 | Keep shared/private features distinct |
| Context Matching | 0.03 | Match user history to next item features |
| Hard Negative | 0.15 | Focus on most confusing negatives |
| SSL | 0.5 | Bridge CF and multimodal embeddings |
| Distillation | 1.6 | Transfer CF structure from teacher |

## Project Structure

```
DDRec/
├── config.py        # Hyperparameters
├── data_utils.py    # Data loading and preprocessing
├── graph_utils.py   # KNN graph construction
├── losses.py        # All loss functions
├── train.py         # Main training script
└── models/
    ├── __init__.py
    └── ddrec.py     # Model definitions (LightGCNTeacher, DDRec)
```

## Usage

### 1. Prepare Dataset

Place your dataset in the working directory with the following files:

```
<dataset_name>/
├── <dataset_name>.inter   # Interaction file (columns: userID, itemID, x_label)
├── image_feat.npy         # Image features (n_items, image_dim)
├── text_feat.npy          # Text features (n_items, text_dim)
```

The `x_label` column uses: `0` = train, `1` = valid, `2` = test.

### 2. Configure

Edit `config.py` to set your dataset path:

```python
DATA_PATH = 'baby'  # change to your dataset directory name
```

### 3. Train

```bash
pip install -r requirements.txt
python train.py
```

Model checkpoints are saved to `checkpoints/ddrec_best.pth`.

## Hyperparameters

Key hyperparameters (defaults from `config.py`):

| Parameter | Default | Description |
|-----------|---------|-------------|
| EMBED_DIM | 1536 | Embedding dimension |
| UI_LAYERS | 4 | LightGCN layers for CF |
| MM_LAYERS | 3 | KNN propagation layers for multimodal |
| BATCH_SIZE | 1536 | Training batch size |
| LR | 0.0005 | Learning rate |
| LAMBDA_SALIENCE | 0.80 | Weight for multimodal features |
| KD_LAMBDA | 1.6 | Distillation loss weight |

## Datasets

DDRec has been evaluated on:

- **Baby**: Baby product reviews (sparse, density ~0.117%)
- **Clothing**: Apparel product reviews
- **Sports**: Sports product reviews

All datasets require pre-extracted image and text features (e.g., via CLIP or ResNet).
