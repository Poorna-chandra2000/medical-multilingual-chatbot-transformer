# =====================================================================
# STEP 2 · attention.py  -  LET EVERY WORD LOOK AT OTHER WORDS
# =====================================================================
# The most important idea in the Transformer.
#
# Each word creates three vectors:
#   Query (Q): "what am I looking for?"
#   Key   (K): "what do I contain?"
#   Value (V): "what information do I pass on?"
#
#   scores  = Q · Kᵀ / √d      how well each query matches each key
#   weights = softmax(scores)  turn scores into percentages (each row sums to 1)
#   output  = weights · V      a weighted mix of the values
#
# Input : query_input (B, Lq, D), key_value_input (B, Lk, D), mask
# Output: (B, Lq, D)  - same shape as the query input
# =====================================================================

import math
import torch
import torch.nn as nn


def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    """
    The core formula, on its own so it's easy to study.

    Q: (B, H, Lq, d)   K: (B, H, Lk, d)   V: (B, H, Lk, d)
    mask: True = "not allowed to look here"  (broadcast to (B, H, Lq, Lk))
    Returns output (B, H, Lq, d) and weights (B, H, Lq, Lk)
    """
    d = Q.shape[-1]

    # 1. Compare every query with every key -> (B, H, Lq, Lk)
    #    Dividing by sqrt(d) keeps the numbers from getting too big,
    #    which would make softmax too "spiky".
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)

    # 2. Blocked positions get the most negative number the current dtype
    #    can hold -> weight ~0 after softmax.
    #    (Not a fixed -1e9: with mixed precision on the GPU, scores are
    #    16-bit floats, whose smallest value is about -65504. -1e9 would
    #    overflow and crash.)
    if mask is not None:
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

    # 3. Scores -> percentages (each row adds up to 1)
    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)

    # 4. Weighted mix of the values
    return weights @ V, weights


class MultiHeadAttention(nn.Module):
    """
    Instead of ONE attention with 128 numbers, run H=4 smaller attentions
    with 32 numbers each, in parallel. Each head can learn to focus on
    something different. Then glue the heads back together.

    The SAME class is used for all three attentions:
      encoder self-attention : query = key/value = question
      decoder self-attention : query = key/value = answer   (+ causal mask)
      cross-attention        : query = answer, key/value = encoder output
    """

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must divide by num_heads"

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads           # d = 128 / 4 = 32

        # Three Linear layers make Q, K and V from the input vectors
        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        # One Linear layer mixes the heads' results back together
        self.out = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        # The last attention weights, kept so you can look at them
        # (test_model.py prints them). Not used for training.
        self.attention_weights = None

    def split_heads(self, x):
        # (B, L, D) -> (B, L, H, d) -> (B, H, L, d)
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def join_heads(self, x):
        # (B, H, L, d) -> (B, L, H, d) -> (B, L, D)
        B, H, L, d = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * d)

    def forward(self, query_input, key_value_input, mask=None):
        Q = self.split_heads(self.query(query_input))        # (B, H, Lq, d)
        K = self.split_heads(self.key(key_value_input))      # (B, H, Lk, d)
        V = self.split_heads(self.value(key_value_input))    # (B, H, Lk, d)

        output, weights = scaled_dot_product_attention(Q, K, V, mask, self.dropout)
        self.attention_weights = weights.detach()

        return self.out(self.join_heads(output))              # (B, Lq, D)
