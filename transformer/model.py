# =====================================================================
# STEP 7 · model.py  -  WIRE EVERYTHING TOGETHER
# =====================================================================
# This file builds nothing new. It just connects steps 1-6:
#
#   question ids ─► Embedding (1) ─► Encoder (5) ─────► memory
#                    + source mask (4)                     │
#                                                          ▼ cross-attention
#   answer ids ───► Embedding (1) ─► Decoder (6) ◄─────────┘
#                    + target mask (4)     │
#                                          ▼
#                                    Linear layer
#                                          │
#                                          ▼
#                       a score for every word in the vocabulary
#
# Steps 2 (attention) and 3 (feed-forward) live inside the encoder and
# decoder layers.
# =====================================================================

import torch.nn as nn

from .embeddings import TransformerEmbedding
from .masks import make_source_mask, make_target_mask
from .encoder import Encoder
from .decoder import Decoder


class MedicalTransformer(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_heads,
                 num_encoder_layers, num_decoder_layers,
                 max_length, dropout=0.1):
        super().__init__()

        # Step 1: one embedding shared by questions and answers
        # (they use the same vocabulary).
        self.embedding = TransformerEmbedding(vocab_size, embedding_dim,
                                              max_length, dropout)
        # Step 5 and Step 6
        self.encoder = Encoder(num_encoder_layers, embedding_dim, num_heads, dropout)
        self.decoder = Decoder(num_decoder_layers, embedding_dim, num_heads, dropout)

        # Final layer: 128 numbers -> one score per vocabulary word.
        # The highest score is the predicted next word.
        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def encode(self, source):
        """question ids (B, Ls) -> memory (B, Ls, D), source_mask"""
        source_mask = make_source_mask(source)
        memory = self.encoder(self.embedding(source), source_mask)
        return memory, source_mask

    def decode(self, target, memory, source_mask):
        """answer-so-far ids (B, Lt) + memory -> scores (B, Lt, vocab_size)"""
        target_mask = make_target_mask(target)
        x = self.decoder(self.embedding(target), memory, target_mask, source_mask)
        return self.output_layer(x)

    def forward(self, source, target):
        """Training: encode the question, then decode the whole answer at once."""
        memory, source_mask = self.encode(source)
        return self.decode(target, memory, source_mask)
