# =====================================================================
# STEP 5 · encoder.py  -  UNDERSTAND THE QUESTION
# =====================================================================
# One EncoderLayer = two sub-layers, each wrapped in "Add & Norm":
#
#     x = LayerNorm(x + Dropout(SelfAttention(x)))
#     x = LayerNorm(x + Dropout(FeedForward(x)))
#
#   "Add"  = residual connection: keep the old x, add new info on top.
#            Helps gradients flow through many stacked layers.
#   "Norm" = LayerNorm keeps the numbers in a stable range.
#
# The Encoder stacks N of these layers (we use 3).
#
# Input : embedded question (B, Ls, D) + source mask
# Output: "memory" (B, Ls, D) - a context-aware vector for every
#         question word. The decoder reads this through cross-attention.
# =====================================================================

import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import FeedForward


class EncoderLayer(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, source_mask):
        # (a) Self-attention: every question word looks at every other
        #     question word (padding is blocked by source_mask).
        x = self.norm1(x + self.dropout(self.self_attention(x, x, source_mask)))
        # (b) Feed-forward: each word is processed on its own.
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x


class Encoder(nn.Module):

    def __init__(self, num_layers, embedding_dim, num_heads, dropout):
        super().__init__()
        # nn.ModuleList = a Python list that PyTorch knows holds layers
        # (so their weights are trained and saved).
        self.layers = nn.ModuleList(
            [EncoderLayer(embedding_dim, num_heads, dropout) for _ in range(num_layers)])

    def forward(self, x, source_mask):
        for layer in self.layers:      # output of one layer feeds the next
            x = layer(x, source_mask)
        return x
