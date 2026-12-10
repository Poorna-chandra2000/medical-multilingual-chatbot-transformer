# =====================================================================
# STEP 1 · embeddings.py  -  WORD IDs -> VECTORS (WITH WORD ORDER)
# =====================================================================
# Input : token IDs              shape (B, L)        e.g. [[2, 41, 9, 56, 3]]
# Output: one vector per token   shape (B, L, D)     D = 128 numbers each
#
# Two things are added together:
#   1. Token embedding      - what the word MEANS   (learned)
#   2. Positional encoding  - WHERE the word is     (fixed sine/cosine waves)
#
# Shape names used in all transformer/ files:
#   B = batch size, L = sequence length, D = embedding_dim,
#   H = number of heads, d = D // H (numbers per head)
# =====================================================================

import math
import torch
import torch.nn as nn

from config import PAD_ID


class PositionalEncoding(nn.Module):
    """
    Attention by itself has no idea of word order:
    "what causes asthma" and "asthma causes what" would look identical.

    So every position gets a unique "fingerprint" made of sine and cosine
    waves of different speeds (formula from the paper):

        PE(pos, 2i)   = sin(pos / 10000^(2i/D))     even columns
        PE(pos, 2i+1) = cos(pos / 10000^(2i/D))     odd columns

    These numbers are FIXED - nothing here is trained.
    """

    def __init__(self, embedding_dim, max_length):
        super().__init__()

        position = torch.arange(max_length).unsqueeze(1)          # (max_length, 1)
        speed = torch.exp(torch.arange(0, embedding_dim, 2)
                          * (-math.log(10000.0) / embedding_dim))  # (D/2,)

        pe = torch.zeros(max_length, embedding_dim)
        pe[:, 0::2] = torch.sin(position * speed)
        pe[:, 1::2] = torch.cos(position * speed)

        # register_buffer: saved with the model and moved to the GPU with it,
        # but NOT a trainable weight.
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, L, D) -> add the patterns for positions 0 .. L-1
        return x + self.pe[: x.shape[1]]


class TransformerEmbedding(nn.Module):
    """
    token IDs (B, L)  ->  token vectors * sqrt(D)  +  position patterns  ->  (B, L, D)
    """

    def __init__(self, vocab_size, embedding_dim, max_length, dropout):
        super().__init__()
        self.embedding_dim = embedding_dim

        # A lookup table: row i is the vector for word i. Starts random,
        # learned during training. The <PAD> row is kept at zero.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim,
                                            padding_idx=PAD_ID)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        # The paper multiplies by sqrt(D) so word meaning isn't drowned out
        # by the position pattern (both end up a similar size).
        x = self.token_embedding(ids) * math.sqrt(self.embedding_dim)
        x = self.positional_encoding(x)
        return self.dropout(x)
