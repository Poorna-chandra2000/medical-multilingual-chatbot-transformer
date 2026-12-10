# =====================================================================
# STEP 3 · feed_forward.py  -  PROCESS EACH WORD ON ITS OWN
# =====================================================================
# Attention MIXES information between words.
# The feed-forward network then THINKS about each word separately:
#
#     128 numbers -> Linear -> 512 -> ReLU -> Linear -> 128 numbers
#
# Input : (B, L, D)      Output: (B, L, D)
# =====================================================================

import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embedding_dim, dropout):
        super().__init__()
        hidden = embedding_dim * 4          # the paper uses 4x: 128 -> 512

        self.net = nn.Sequential(
            nn.Linear(embedding_dim, hidden),   # expand
            nn.ReLU(),                          # keep positives, zero negatives
            nn.Dropout(dropout),
            nn.Linear(hidden, embedding_dim),   # shrink back
        )

    def forward(self, x):
        return self.net(x)
