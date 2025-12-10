#!/usr/bin/env python3
"""
Prophet Neural Expert Predictor

Dense transformer model for predicting future expert selections in MoE models.
Supports Top-K expert prediction for models like Mixtral, Qwen-MoE, DeepSeek-MoE.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional


class ProphetPredictor(nn.Module):
    """
    Prophet neural predictor for Multi-Expert MoE selection.
    Uses dense transformer architecture with cross-layer attention.

    Architecture:
    - Expert embeddings + Layer positional embeddings
    - 4-layer Transformer encoder
    - Cross-layer attention mechanism
    - Pattern memory bank for common routing patterns
    - Multi-label prediction head (BCE loss)

    Args:
        num_experts: Number of experts in the target MoE model
        top_k: Number of experts selected per token (for multi-label prediction)
        model_dim: Hidden dimension of the transformer
        num_heads: Number of attention heads
        ff_dim: Feedforward dimension
        num_layers: Number of transformer encoder layers
        dropout: Dropout rate
        max_seq_len: Maximum sequence length
        max_moe_layers: Maximum number of MoE layers (for layer embeddings)
    """

    def __init__(self,
                 num_experts: int = 64,
                 top_k: int = 4,
                 model_dim: int = 320,
                 num_heads: int = 10,
                 ff_dim: int = 1280,
                 num_layers: int = 4,
                 dropout: float = 0.1,
                 max_seq_len: int = 1024,
                 max_moe_layers: int = 64):
        super().__init__()

        self.num_experts = num_experts
        self.top_k = top_k
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_seq_len = max_seq_len
        self.max_moe_layers = max_moe_layers

        # Expert embedding layer
        self.expert_embedding = nn.Embedding(num_experts + 1, model_dim)  # +1 for padding

        # Layer position embedding
        self.layer_embedding = nn.Embedding(max_moe_layers, model_dim)

        # Token positional encoding (sinusoidal)
        self.register_buffer('token_pos_encoding',
                           self._create_sinusoidal_encoding(max_seq_len, model_dim))

        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )

        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        # Cross-layer attention mechanism
        self.cross_layer_attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Pattern memory bank
        self.num_patterns = 64
        self.pattern_memory = nn.Parameter(torch.randn(self.num_patterns, model_dim))

        # Pattern attention
        self.pattern_attention = nn.MultiheadAttention(
            embed_dim=model_dim,
            num_heads=num_heads // 2,
            dropout=dropout,
            batch_first=True
        )

        # Layer normalization
        self.layer_norm = nn.LayerNorm(model_dim)
        self.dropout = nn.Dropout(dropout)

        # Prediction heads
        self.expert_predictor = nn.Sequential(
            nn.Linear(model_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, ff_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim // 2, num_experts)
        )

        # Confidence predictor
        self.confidence_predictor = nn.Sequential(
            nn.Linear(model_dim, model_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim // 2, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _create_sinusoidal_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pos_encoding = torch.zeros(max_len, d_model)
        pos_encoding[:, 0::2] = torch.sin(position * div_term)
        pos_encoding[:, 1::2] = torch.cos(position * div_term)
        return pos_encoding.unsqueeze(0)

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0, std=0.02)
        nn.init.xavier_uniform_(self.pattern_memory)

    def forward(self,
                expert_ids: torch.Tensor,
                layer_ids: torch.Tensor,
                token_positions: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Forward pass for expert prediction.

        Args:
            expert_ids: Expert indices from context window [Batch, Seq, K]
            layer_ids: Layer indices for each position [Batch, Seq]
            token_positions: Optional token positions for positional encoding

        Returns:
            Dictionary containing:
            - expert_logits: Logits for each expert [Batch, NumExperts]
            - confidence: Prediction confidence [Batch, 1]
            - attention_weights: Cross-layer attention weights
        """
        batch_size, seq_len, k = expert_ids.shape

        # Embed experts: [B, S, K] -> [B, S, K, D]
        expert_embeds = self.expert_embedding(expert_ids)

        # Aggregate experts (mean) -> [B, S, D]
        expert_embeds = expert_embeds.mean(dim=2)

        # Add layer positional encoding
        layer_embeds = self.layer_embedding(layer_ids)
        embeddings = expert_embeds + layer_embeds

        if token_positions is not None:
            token_pos = self.token_pos_encoding[:, :seq_len, :]
            embeddings = embeddings + token_pos

        embeddings = self.dropout(embeddings)
        encoded = self.transformer_encoder(embeddings)

        # Cross-layer attention
        cross_attn_out, cross_attn_weights = self.cross_layer_attention(
            encoded[:, -1:, :],
            encoded,
            encoded
        )

        # Pattern matching
        pattern_queries = cross_attn_out
        pattern_keys = self.pattern_memory.unsqueeze(0).expand(batch_size, -1, -1)
        pattern_out, _ = self.pattern_attention(pattern_queries, pattern_keys, pattern_keys)

        combined = cross_attn_out + pattern_out
        combined = self.layer_norm(combined)
        combined = combined.squeeze(1)

        expert_logits = self.expert_predictor(combined)
        confidence = self.confidence_predictor(combined)

        return {
            'expert_logits': expert_logits,
            'confidence': confidence,
            'attention_weights': cross_attn_weights
        }


class ProphetTrainer:
    """
    Trainer for ProphetPredictor model.

    Uses multi-label BCE loss for expert prediction and MSE loss for confidence.

    Args:
        model: ProphetPredictor instance
        learning_rate: Learning rate for AdamW optimizer
        weight_decay: Weight decay for regularization
    """

    def __init__(self,
                 model: ProphetPredictor,
                 learning_rate: float = 1e-4,
                 weight_decay: float = 1e-5):
        self.model = model
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )

        # Multi-label loss
        self.expert_loss_fn = nn.BCEWithLogitsLoss()
        self.confidence_loss_fn = nn.MSELoss()

        self.lambda_expert = 1.0
        self.lambda_confidence = 0.1

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """
        Single training step.

        Args:
            batch: Dictionary containing:
                - expert_ids: [Batch, Seq, K] expert indices
                - layer_ids: [Batch, Seq] layer indices
                - target_experts_multihot: [Batch, NumExperts] multi-hot targets

        Returns:
            Dictionary with loss values and accuracy
        """
        self.model.train()

        outputs = self.model(
            batch['expert_ids'],
            batch['layer_ids'],
            batch.get('token_positions')
        )

        # Target experts should be multi-hot: [Batch, NumExperts]
        expert_loss = self.expert_loss_fn(
            outputs['expert_logits'],
            batch['target_experts_multihot']
        )

        # Calculate accuracy for confidence
        with torch.no_grad():
            k = self.model.top_k
            _, top_indices = torch.topk(outputs['expert_logits'], k, dim=-1)

            # Create multi-hot for predictions
            pred_multihot = torch.zeros_like(batch['target_experts_multihot'])
            pred_multihot.scatter_(1, top_indices, 1.0)

            # Intersection over K
            intersection = (pred_multihot * batch['target_experts_multihot']).sum(dim=1)
            accuracy = (intersection / k).unsqueeze(1)

        confidence_loss = self.confidence_loss_fn(
            outputs['confidence'],
            accuracy
        )

        total_loss = (self.lambda_expert * expert_loss +
                     self.lambda_confidence * confidence_loss)

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return {
            'total_loss': total_loss.item(),
            'expert_loss': expert_loss.item(),
            'confidence_loss': confidence_loss.item(),
            'accuracy': accuracy.mean().item()
        }
