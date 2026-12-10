# =====================================================================
# model.py  -  AN ENCODER-DECODER TRANSFORMER, BUILT FROM SCRATCH
# =====================================================================
# This follows the original paper "Attention Is All You Need" (2017).
# We do NOT use nn.Transformer. We only use basic PyTorch building
# blocks: nn.Linear, nn.Embedding, nn.LayerNorm, nn.Dropout.
#
# The pieces, from smallest to biggest:
#
#   1. PositionalEncoding   - tells the model the ORDER of words
#   2. MultiHeadAttention   - lets every word look at other words
#   3. FeedForward          - a small 2-layer network applied to each word
#   4. EncoderLayer         - self-attention + feed-forward
#   5. DecoderLayer         - masked self-attention + cross-attention + feed-forward
#   6. UniversityTransformer- embeddings + N encoder layers + N decoder layers
#                             + final linear layer
#
#   question ids --> embed --> [EncoderLayer x 3] --> memory --+
#                                                              |
#   answer ids   --> embed --> [DecoderLayer x 3] <------------+
#                                     |                 (cross-attention)
#                               Linear layer
#                                     |
#                      a score for every word in the vocab
#
# SHAPE NAMES used in the comments:
#   B = batch size        (how many sentences at once)
#   L = sequence length   (how many tokens per sentence)
#   D = embedding_dim     (128 numbers per token)
#   H = num_heads         (4 attention heads)
#   d = D // H            (32 numbers per head)
#
# MASK CONVENTION: in every mask, True = "NOT allowed to look here".
# =====================================================================

import math
import torch
import torch.nn as nn

from config import PAD_ID


# =====================================================================
# 1. POSITIONAL ENCODING
# =====================================================================
# Attention has no idea of word order: "what the fee" and "fee the what"
# would look identical. So we ADD a unique pattern to each position.
#
# The paper uses sine and cosine waves of different speeds:
#   PE(pos, 2i)   = sin(pos / 10000^(2i/D))
#   PE(pos, 2i+1) = cos(pos / 10000^(2i/D))
# Position 0, 1, 2, ... each get a different "fingerprint" of D numbers.
# These are fixed (not learned), so there's nothing to train here.
# =====================================================================
class PositionalEncoding(nn.Module):

    def __init__(self, embedding_dim, max_length):
        super().__init__()

        position = torch.arange(max_length).unsqueeze(1)             # (max_length, 1)
        speed = torch.exp(torch.arange(0, embedding_dim, 2)
                          * (-math.log(10000.0) / embedding_dim))     # (D/2,)

        pe = torch.zeros(max_length, embedding_dim)
        pe[:, 0::2] = torch.sin(position * speed)   # even columns: sine
        pe[:, 1::2] = torch.cos(position * speed)   # odd columns: cosine

        # register_buffer = saved with the model and moved to GPU with it,
        # but NOT a trainable weight.
        self.register_buffer("pe", pe)

    def forward(self, x):
        # x: (B, L, D)  ->  add the first L position patterns
        return x + self.pe[: x.shape[1]]


# =====================================================================
# 2. MULTI-HEAD ATTENTION
# =====================================================================
# Attention answers: "for each word, which OTHER words matter, and how much?"
#
# Each word makes three vectors with three Linear layers:
#   Query (Q) : "what am I looking for?"
#   Key   (K) : "what do I contain?"
#   Value (V) : "what information do I pass on?"
#
#   scores  = Q x K^T / sqrt(d)    how well each query matches each key
#   weights = softmax(scores)      turn scores into percentages (sum = 1)
#   output  = weights x V          a weighted mix of the values
#
# MULTI-HEAD: instead of one attention with 128 numbers, we run 4 smaller
# attentions with 32 numbers each, in parallel. Each head can learn to
# focus on something different (e.g. one on "fee", one on "hostel").
# Then we glue the 4 results back together.
#
# The SAME class is used for all three kinds of attention:
#   encoder self-attention : query = key = value = question
#   decoder self-attention : query = key = value = answer   (+ causal mask)
#   cross-attention        : query = answer, key = value = encoder output
# =====================================================================
class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must divide by num_heads"

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads          # d = 128 / 4 = 32

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.out = nn.Linear(embedding_dim, embedding_dim)   # mixes the heads together
        self.dropout = nn.Dropout(dropout)

    def split_heads(self, x):
        # (B, L, D) -> (B, H, L, d)   e.g. (16, 10, 128) -> (16, 4, 10, 32)
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, query_input, key_value_input, mask=None):
        # 1. Make Q, K, V and split them into heads
        Q = self.split_heads(self.query(query_input))       # (B, H, Lq, d)
        K = self.split_heads(self.key(key_value_input))     # (B, H, Lk, d)
        V = self.split_heads(self.value(key_value_input))   # (B, H, Lk, d)

        # 2. Scores: how much does each query word match each key word?
        #    Divide by sqrt(d) so the numbers don't get too big.
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.head_dim)   # (B, H, Lq, Lk)

        # 3. Masking: blocked positions get a huge negative score,
        #    so after softmax their weight becomes ~0.
        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        # 4. Softmax over the keys -> attention weights (each row sums to 1)
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 5. Weighted sum of the values
        output = weights @ V                                 # (B, H, Lq, d)

        # 6. Glue the heads back together: (B, H, Lq, d) -> (B, Lq, D)
        B, H, Lq, d = output.shape
        output = output.transpose(1, 2).contiguous().view(B, Lq, H * d)

        return self.out(output)


# =====================================================================
# 3. FEED-FORWARD NETWORK
# =====================================================================
# After attention has MIXED information between words, this small network
# PROCESSES each word on its own:  128 -> 512 -> ReLU -> 128
# =====================================================================
class FeedForward(nn.Module):

    def __init__(self, embedding_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 4),   # 128 -> 512
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim * 4, embedding_dim),   # 512 -> 128
        )

    def forward(self, x):
        return self.net(x)


# =====================================================================
# 4. ENCODER LAYER
# =====================================================================
# Each sub-layer is wrapped in "Add & Norm" (exactly like the paper):
#   x = LayerNorm(x + Dropout(SubLayer(x)))
#
#   "Add"  = residual connection: keep the original x and add the new
#            information on top. Helps gradients flow through deep stacks.
#   "Norm" = LayerNorm keeps the numbers in a stable range.
# =====================================================================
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
        #     question word (except padding).
        x = self.norm1(x + self.dropout(self.self_attention(x, x, source_mask)))
        # (b) Feed-forward on each word
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x


# =====================================================================
# 5. DECODER LAYER
# =====================================================================
# Same idea, but with THREE sub-layers:
#   (a) Masked self-attention : look at answer words written so far
#                               (causal mask = no peeking at the future)
#   (b) Cross-attention       : look at the ENCODER's output (the question)
#                               query = answer, key/value = question
#   (c) Feed-forward
# =====================================================================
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
        # (b) Cross-attention: the answer asks questions of the question!
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, source_mask)))
        # (c) Feed-forward
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x


# =====================================================================
# 6. THE FULL TRANSFORMER
# =====================================================================
class UniversityTransformer(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_heads,
                 num_encoder_layers, num_decoder_layers,
                 max_length, dropout=0.1):
        super().__init__()
        self.embedding_dim = embedding_dim

        # Token embedding: word ID -> vector of 128 numbers (learned).
        # Shared by encoder and decoder (questions and answers use the
        # same vocabulary). padding_idx keeps the <PAD> vector at zero.
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim,
                                            padding_idx=PAD_ID)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_length)
        self.dropout = nn.Dropout(dropout)

        # The stacks: nn.ModuleList is just a Python list that PyTorch
        # knows contains layers (so their weights get trained and saved).
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(embedding_dim, num_heads, dropout)
             for _ in range(num_encoder_layers)])
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(embedding_dim, num_heads, dropout)
             for _ in range(num_decoder_layers)])

        # Final layer: 128 numbers -> one score per word in the vocabulary
        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    # -----------------------------------------------------------------
    # ids (B, L) -> vectors (B, L, D)
    # The paper multiplies embeddings by sqrt(D) so they aren't drowned
    # out by the positional encoding.
    # -----------------------------------------------------------------
    def embed(self, ids):
        x = self.token_embedding(ids) * math.sqrt(self.embedding_dim)
        x = self.positional_encoding(x)
        return self.dropout(x)

    # -----------------------------------------------------------------
    # MASKS  (True = blocked)
    # -----------------------------------------------------------------
    def make_source_mask(self, source):
        # Block attention TO padding tokens in the question.
        # (B, L) -> (B, 1, 1, L): the extra 1s let it broadcast over
        # every head and every query position.
        return (source == PAD_ID)[:, None, None, :]

    def make_target_mask(self, target):
        L = target.shape[1]
        # Causal mask: position i may only look at positions 0..i
        #   [[F T T T]
        #    [F F T T]      True above the diagonal = the future = blocked
        #    [F F F T]
        #    [F F F F]]
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool,
                                       device=target.device), diagonal=1)
        padding = (target == PAD_ID)[:, None, None, :]   # (B, 1, 1, L)
        return causal[None, None, :, :] | padding          # (B, 1, L, L)

    # -----------------------------------------------------------------
    # ENCODER: question ids -> "memory" (B, Ls, D)
    # Separate method so chat.py can run the encoder only ONCE per question.
    # -----------------------------------------------------------------
    def encode(self, source):
        source_mask = self.make_source_mask(source)
        x = self.embed(source)
        for layer in self.encoder_layers:
            x = layer(x, source_mask)
        return x, source_mask

    # -----------------------------------------------------------------
    # DECODER: answer-so-far ids + memory -> scores (B, Lt, vocab_size)
    # -----------------------------------------------------------------
    def decode(self, target, memory, source_mask):
        target_mask = self.make_target_mask(target)
        x = self.embed(target)
        for layer in self.decoder_layers:
            x = layer(x, memory, target_mask, source_mask)
        return self.output_layer(x)

    # -----------------------------------------------------------------
    # Training uses both at once.
    # -----------------------------------------------------------------
    def forward(self, source, target):
        memory, source_mask = self.encode(source)
        return self.decode(target, memory, source_mask)
