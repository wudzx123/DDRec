"""
Hyperparameters for DDRec training.
Modify these values to experiment with different configurations.
"""

# =============================================================================
# Dataset Configuration
# =============================================================================
DATA_PATH = 'baby'

# =============================================================================
# Model Architecture
# =============================================================================
EMBED_DIM = 1536
UI_LAYERS = 4          # Number of graph convolution layers for user-item interactions
MM_LAYERS = 3          # Number of layers for multimodal graph propagation (KNN)
DROPOUT = 0.15

# Multimodal fusion weights (image vs. text contribution to shared features)
IMG_WEIGHT = 0.6
TXT_WEIGHT = 0.4

# =============================================================================
# Training
# =============================================================================
BATCH_SIZE = 1536
N_EPOCHS = 450
LR = 0.0005
WEIGHT_DECAY = 5e-5
PATIENCE = 10
N_NEG = 16             # Number of negative samples per positive interaction

# =============================================================================
# Context and History
# =============================================================================
CONTEXT_LEN = 30       # Maximum number of historical items used for context extraction
TIME_DECAY = 0.8      # Decay factor for time-weighted context aggregation

# =============================================================================
# Loss Coefficients
# =============================================================================
LAMBDA_ALIGN = 0.05    # Cross-modal alignment loss weight
LAMBDA_ORTHO = 0.005  # Orthogonality loss weight (keeps shared/private features distinct)
LAMBDA_CONTEXT = 0.03  # Context matching loss weight
LAMBDA_SALIENCE = 0.80 # Salience weight for multimodal feature integration
LAMBDA_HARD_NEG = 0.15 # Hard negative sampling loss weight
SSL_LAMBDA = 0.5       # Self-supervised contrastive loss weight
SSL_TEMP = 0.5         # Temperature for contrastive loss

# =============================================================================
# Knowledge Distillation
# =============================================================================
KD_TEMP = 1.5          # Temperature for distillation loss
KD_LAMBDA = 1.6        # Distillation loss weight
ALIGN_TEMP = 0.12     # Temperature for cross-modal alignment loss

# =============================================================================
# Teacher Model Pretraining
# =============================================================================
TEACHER_EPOCHS = 80    # Number of epochs to pretrain the LightGCN teacher
TEACHER_LR = 0.001
