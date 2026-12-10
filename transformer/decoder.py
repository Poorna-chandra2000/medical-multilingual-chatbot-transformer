# =====================================================================
# STEP 6 · decoder.py  -  WRITE THE ANSWER
# =====================================================================
# One DecoderLayer = THREE sub-layers, each wrapped in "Add & Norm":
#
#   (a) Masked self-attention : look at the answer words written so far
#                               (causal mask = no peeking at the future)
#   (b) Cross-attention       : look at the ENCODER's memory (the question)
#                               query = answer, key/value = question
#   (c) Feed-forward          : process each word on its own
#
# Cross-attention is the bridge between question and answer:
# it's how "asthma" in the question ends up in the answer.
#
# Input : embedded answer-so-far (B, Lt, D), memory (B, Ls, D), masks
# Output: (B, Lt, D)
# =====================================================================

import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import FeedForward


class DecoderLayer(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.cross_attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, target_mask, source_mask):
        # (a) Masked self-attention over the answer
        x = self.norm1(x + self.dropout(self.self_attention(x, x, target_mask)))
        # (b) Cross-attention: answer (query) looks at the question (memory)
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, source_mask)))
        # (c) Feed-forward
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x


class Decoder(nn.Module):

    def __init__(self, num_layers, embedding_dim, num_heads, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(embedding_dim, num_heads, dropout) for _ in range(num_layers)])

    def forward(self, x, memory, target_mask, source_mask):
        for layer in self.layers:
            x = layer(x, memory, target_mask, source_mask)
        return x
