"""
Traffic Transformer Model Architecture

This module contains the neural network architecture definitions for the traffic prediction model.
Extracted and adapted from the training notebook for production inference.
"""

import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Union, Tuple, List


class PositionalEncoding(nn.Module):
    """
    Positional Encoding module with enhanced dimension checking and error handling.

    batch_first=True adds one encoding per timestep of a [batch, seq, dim] input, and
    batch_first=False per timestep of a [seq, batch, dim] input. None keeps the legacy
    behaviour, which guesses the layout from the shape (the PEMS-BAY checkpoint was
    trained with it); at batch size 1 that guess gives every timestep the same encoding.
    """
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 50000,
                 batch_first: Optional[bool] = None):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.batch_first = batch_first

        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for positional encoding, got {d_model}")

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()

        div_term_indices = torch.arange(0, d_model, 2).float()
        div_term = torch.exp(div_term_indices * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0).transpose(0, 1)  # Shape: [max_len, 1, d_model]
        self.register_buffer('pe', pe)
        self.d_model = d_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape [seq_len, batch_size, d_model] or [batch_size, seq_len, d_model]
        Returns:
            Tensor with positional encoding added
        """
        if x.size(-1) != self.d_model:
            raise ValueError(f"Input feature dimension {x.size(-1)} doesn't match "
                           f"positional encoding dimension {self.d_model}")

        if self.batch_first is True:
            return self.dropout(x + self.pe[:x.size(1)].transpose(0, 1))
        if self.batch_first is False:
            return self.dropout(x + self.pe[:x.size(0)])

        # Legacy: guess the layout from the shape
        # Handle batch-first format
        if len(x.shape) == 3 and x.size(0) > x.size(1):
            # Likely batch-first: [batch, seq, dim]
            x = x.transpose(0, 1)  # Convert to [seq, batch, dim]
            max_len = min(x.size(0), self.pe.size(0))
            x = x + self.pe[:max_len, :]
            x = x.transpose(0, 1)  # Convert back to [batch, seq, dim]
        else:
            # Sequence-first: [seq, batch, dim]
            max_len = min(x.size(0), self.pe.size(0))
            x = x + self.pe[:max_len, :]

        return self.dropout(x)


class FeatureAttention(nn.Module):
    """
    Feature-wise attention module that processes each feature group separately.
    """
    def __init__(
        self,
        feature_dims: Dict[str, int],
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        max_seq_length: int = 50000,
        batch_first: Optional[bool] = None
    ):
        super(FeatureAttention, self).__init__()

        self.feature_dims = feature_dims
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads

        # Feature keys excluding 'concatenated'
        self.feature_keys = [k for k in feature_dims.keys() if k != 'concatenated']

        # Create embedding layers for each feature group
        self.embeddings = nn.ModuleDict({
            name: nn.Linear(dim, hidden_dim)
            for name, dim in feature_dims.items() if name != 'concatenated'
        })

        # Add positional encoding for each feature group
        self.pos_encoders = nn.ModuleDict({
            name: PositionalEncoding(hidden_dim, dropout, max_seq_length, batch_first=batch_first)
            for name in self.feature_keys
        })

        # Feature-specific transformer blocks
        self.feature_transformers = nn.ModuleDict({
            name: nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 4,
                dropout=dropout,
                batch_first=True,
                activation='gelu'
            )
            for name in self.feature_keys
        })

        # Context-adaptive feature weights
        self.context_encoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, len(self.feature_keys))
        )

        # Cross-attention for fusion
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # Fusion layer
        self.fusion_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Store attention weights and feature importances
        self.attention_weights = None
        self.feature_importances = {}

    def forward(self, feature_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Process feature groups with dedicated attention

        Args:
            feature_dict: Dictionary of feature tensors with shape [batch, seq, feature_dim]

        Returns:
            Combined representation with shape [batch, seq, hidden_dim]
        """
        # Skip if no valid features
        if all(name not in feature_dict for name in self.feature_keys):
            batch_size = next(iter(feature_dict.values())).size(0)
            seq_len = next(iter(feature_dict.values())).size(1)
            device = next(iter(feature_dict.values())).device
            return torch.zeros(batch_size, seq_len, self.hidden_dim, device=device)

        # Process each feature group independently
        feature_outputs = {}
        for name in self.feature_keys:
            if name not in feature_dict:
                continue

            # Embed feature to common dimension
            embedded = self.embeddings[name](feature_dict[name])

            # Apply positional encoding
            embedded = self.pos_encoders[name](embedded)

            # Process with transformer
            transformed = self.feature_transformers[name](embedded)

            feature_outputs[name] = transformed

        # Calculate context-based weights
        if 'traffic' in feature_outputs:
            context_features = feature_outputs['traffic']
        else:
            context_features = torch.stack(list(feature_outputs.values())).mean(dim=0)

        # Generate global context vector
        global_context = context_features.mean(dim=1, keepdim=True)  # [batch, 1, hidden_dim]

        # Predict dynamic feature weights
        raw_weights = self.context_encoder(global_context).squeeze(1)  # [batch, num_features]
        normalized_weights = torch.softmax(raw_weights, dim=1)  # [batch, num_features]

        # Store feature importances
        self.feature_importances = {
            name: normalized_weights[:, i].mean().item()
            for i, name in enumerate(self.feature_keys) if name in feature_outputs
        }

        # Weighted combination
        combined_features = None
        for i, name in enumerate(self.feature_keys):
            if name not in feature_outputs:
                continue

            feature_weight = normalized_weights[:, i].view(-1, 1, 1)
            weighted_feature = feature_weight * feature_outputs[name]

            if combined_features is None:
                combined_features = weighted_feature
            else:
                combined_features = combined_features + weighted_feature

        if combined_features is None:
            batch_size = next(iter(feature_dict.values())).size(0)
            seq_len = next(iter(feature_dict.values())).size(1)
            device = next(iter(feature_dict.values())).device
            return torch.zeros(batch_size, seq_len, self.hidden_dim, device=device)

        # Apply cross-attention if we have at least 2 feature groups
        if len(feature_outputs) >= 2:
            traffic_features = feature_outputs.get('traffic', combined_features)
            attn_output, attn_weights = self.cross_attention(
                traffic_features, combined_features, combined_features
            )
            self.attention_weights = attn_weights

            fusion_input = torch.cat([combined_features, attn_output], dim=2)
            combined_features = self.fusion_layer(fusion_input)

        return combined_features


class TransformerDecoderLayer(nn.Module):
    """
    Transformer decoder layer with self-attention, cross-attention, and feedforward network.
    """
    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 256,
        dropout: float = 0.1,
        activation: str = "gelu",
        batch_first: bool = True
    ):
        super(TransformerDecoderLayer, self).__init__()

        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=batch_first
        )

        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=batch_first
        )

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # Self-attention
        tgt2, _ = self.self_attn(tgt, tgt, tgt, attn_mask=tgt_mask)
        tgt = tgt + self.dropout1(tgt2)
        tgt = self.norm1(tgt)

        # Cross-attention
        tgt2, _ = self.cross_attn(tgt, memory, memory, attn_mask=memory_mask)
        tgt = tgt + self.dropout2(tgt2)
        tgt = self.norm2(tgt)

        # Feedforward
        tgt2 = self.linear2(self.dropout(self.activation(self.linear1(tgt))))
        tgt = tgt + self.dropout3(tgt2)
        tgt = self.norm3(tgt)

        return tgt


class TransformerDecoder(nn.Module):
    """
    Full transformer decoder consisting of multiple decoder layers.
    """
    def __init__(self, decoder_layer, num_layers: int, norm=None):
        super(TransformerDecoder, self).__init__()

        self.layers = nn.ModuleList([
            copy.deepcopy(decoder_layer) for _ in range(num_layers)
        ])
        self.norm = norm
        self.num_layers = num_layers

    def forward(
        self,
        tgt: torch.Tensor,
        memory: torch.Tensor,
        tgt_mask: Optional[torch.Tensor] = None,
        memory_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        output = tgt

        for layer in self.layers:
            output = layer(output, memory, tgt_mask=tgt_mask, memory_mask=memory_mask)

        if self.norm is not None:
            output = self.norm(output)

        return output


class TrafficTransformer(nn.Module):
    """
    Traffic Transformer Model with encoder-decoder architecture for multi-step prediction.
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_heads: int,
        num_features: int,
        dropout: float = 0.1,
        ff_dim_multiplier: int = 4,
        activation: str = 'gelu',
        decoder_type: str = 'linear',
        pred_len: int = 12,
        feature_dims: Optional[Dict[str, int]] = None,
        max_seq_length: int = 50000,
        num_decoder_layers: int = 3,
        batch_first: Optional[bool] = None
    ):
        """
        Initialize Traffic Transformer

        batch_first: layout for the positional encoding (see PositionalEncoding). Inputs are
        always [batch, seq, features]; pass True for new models. None keeps the legacy
        behaviour that existing checkpoints were trained with.
        """
        super(TrafficTransformer, self).__init__()

        # Validate dimensions
        if hidden_dim % num_heads != 0:
            raise ValueError(f"Hidden dimension {hidden_dim} must be divisible by number of attention heads {num_heads}")

        if hidden_dim % 2 != 0:
            raise ValueError(f"Hidden dimension {hidden_dim} must be even for positional encoding")

        # Store instance attributes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.num_features = num_features
        self.pred_len = pred_len
        self.input_dim = input_dim
        self.feature_dims = feature_dims or {'traffic': input_dim}
        self.decoder_type = decoder_type
        self.num_decoder_layers = num_decoder_layers

        # Embedding for legacy tensor input
        self.embedding = nn.Linear(input_dim, hidden_dim)

        # Feature-wise attention
        self.feature_attention = FeatureAttention(
            feature_dims=self.feature_dims,
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            max_seq_length=max_seq_length,
            batch_first=batch_first
        )

        # Positional encoding
        self.pos_encoder = PositionalEncoding(hidden_dim, dropout, max_seq_length, batch_first=batch_first)

        # Encoder layers
        self.encoder = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * ff_dim_multiplier,
                dropout=dropout,
                activation=activation,
                batch_first=True
            )
            for _ in range(num_layers)
        ])

        # Decoder based on type
        if decoder_type == 'transformer':
            decoder_layer = TransformerDecoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * ff_dim_multiplier,
                dropout=dropout,
                activation=activation,
                batch_first=True
            )

            self.transformer_decoder = TransformerDecoder(
                decoder_layer=decoder_layer,
                num_layers=num_decoder_layers,
                norm=nn.LayerNorm(hidden_dim)
            )

            self.decoder_proj = nn.Linear(hidden_dim, num_features)
            self.target_embedding = nn.Linear(num_features, hidden_dim)
            self.start_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
            self.register_buffer('causal_mask', self._generate_square_subsequent_mask(pred_len))

        elif decoder_type == 'mlp':
            self.decoder = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, num_features * pred_len)
            )

        elif decoder_type == 'linear':
            self.decoder = nn.Linear(hidden_dim, num_features * pred_len)

        else:
            raise ValueError(f"Invalid decoder type: {decoder_type}")

        # Attention weights storage
        self.attention_weights = None

    def _generate_square_subsequent_mask(self, sz: int) -> torch.Tensor:
        """Generate a causal mask for decoder self-attention"""
        mask = torch.triu(torch.ones(sz, sz), diagonal=1)
        mask = mask.masked_fill(mask == 1, float('-inf'))
        return mask

    def encode(self, src: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Encode the input sequence

        Args:
            src: Input tensor [batch, seq, features] or dictionary of feature tensors

        Returns:
            Encoder output tensor [batch, seq, hidden_dim]
        """
        # Handle different input formats
        if isinstance(src, torch.Tensor):
            src = self.embedding(src)
            src = self.pos_encoder(src)
        else:
            src = self.feature_attention(src)
            if hasattr(self.feature_attention, 'attention_weights'):
                self.attention_weights = self.feature_attention.attention_weights

        # Apply encoder layers
        memory = src
        for layer in self.encoder:
            memory = layer(memory)

        return memory

    def generate(
        self,
        memory: torch.Tensor,
        steps: int = None
    ) -> torch.Tensor:
        """
        Generate predictions autoregressively

        Args:
            memory: Encoder output [batch, seq, hidden_dim]
            steps: Number of steps to generate

        Returns:
            Generated sequence [batch, steps, num_features]
        """
        if steps is None:
            steps = self.pred_len

        if self.decoder_type != 'transformer':
            outputs = self.forward({'memory': memory})
            return outputs

        batch_size = memory.size(0)
        device = memory.device

        decoder_input = self.start_token.expand(batch_size, 1, -1)
        predictions = []

        for i in range(steps):
            tgt_len = decoder_input.size(1)
            decoder_mask = self._generate_square_subsequent_mask(tgt_len).to(device) if tgt_len > 1 else None

            decoder_output = self.transformer_decoder(
                tgt=decoder_input,
                memory=memory,
                tgt_mask=decoder_mask
            )

            last_token = decoder_output[:, -1:]
            next_features = self.decoder_proj(last_token)
            predictions.append(next_features)

            next_token_embedded = self.target_embedding(next_features)
            decoder_input = torch.cat([decoder_input, next_token_embedded], dim=1)

        return torch.cat(predictions, dim=1) if predictions else torch.zeros(batch_size, 0, self.num_features, device=device)

    def forward(self, src: Union[torch.Tensor, Dict[str, torch.Tensor]]) -> torch.Tensor:
        """
        Forward pass through the model

        Args:
            src: Input tensor [batch, seq, features] or dictionary of feature tensors

        Returns:
            Output tensor [batch, pred_len, num_features]
        """
        # Encode input
        memory = self.encode(src)

        # Decode based on type
        if self.decoder_type == 'transformer':
            predictions = self.generate(memory=memory, steps=self.pred_len)
            return predictions
        else:
            # MLP or linear decoder
            output = self.decoder(memory[:, -1, :])
            return output.view(-1, self.pred_len, self.num_features)
