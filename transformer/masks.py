# =====================================================================
# STEP 4 · masks.py  -  WHAT ATTENTION IS NOT ALLOWED TO SEE
# =====================================================================
# Convention: True = BLOCKED.
#
# 1. Source mask : don't look at <PAD> tokens in the question
# 2. Target mask : don't look at <PAD> tokens in the answer
#                  AND don't look at FUTURE words (causal mask)
#
# The masks have extra size-1 dimensions so PyTorch can "broadcast"
# them over every head and every query position automatically.
# =====================================================================

import torch

from config import PAD_ID


def make_source_mask(source):
    """
    source: (B, Ls) token IDs
    returns (B, 1, 1, Ls)  - True where the question has <PAD>

    Example for [2, 20, 21, 3, 0, 0]:
        [False, False, False, False, True, True]
    """
    return (source == PAD_ID)[:, None, None, :]


def make_causal_mask(length, device=None):
    """
    returns (L, L) - True ABOVE the diagonal (= the future)

        word 1 sees: 1           [F T T T]
        word 2 sees: 1 2         [F F T T]
        word 3 sees: 1 2 3       [F F F T]
        word 4 sees: 1 2 3 4     [F F F F]

    Without this, during training the decoder would "cheat" by reading
    the next word instead of predicting it.
    """
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device),
                      diagonal=1)


def make_target_mask(target):
    """
    target: (B, Lt) token IDs
    returns (B, 1, Lt, Lt) - blocked if it's the future OR padding
    """
    causal = make_causal_mask(target.shape[1], target.device)    # (Lt, Lt)
    padding = (target == PAD_ID)[:, None, None, :]                # (B, 1, 1, Lt)
    return causal[None, None, :, :] | padding                     # (B, 1, Lt, Lt)
