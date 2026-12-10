# =====================================================================
# dataset.py  -  PREPARES Q&A PAIRS FOR TRAINING
# =====================================================================
# For each Q&A pair we create two lists of IDs:
#
#   source (goes to ENCODER):  <BOS> what is ( are ) asthma ? <EOS>
#   target (goes to DECODER):  <BOS> asthma is a chronic lung disease ... <EOS>
#
# PyTorch's DataLoader then groups them into batches.
# =====================================================================

import json
import torch

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence

from config import PAD_ID, BOS_ID, EOS_ID, MAX_LENGTH, VALIDATION_SPLIT


def text_to_ids(tokenizer, text, max_length=MAX_LENGTH):
    """
    Turn a sentence into  [BOS, word ids..., EOS]  and cut it to max_length.
    Shared by dataset.py (training) and chat.py (chatting), so both
    prepare text in exactly the same way.
    """
    ids = [BOS_ID] + tokenizer.encode(text) + [EOS_ID]
    ids = ids[:max_length]   # cut if too long ...
    ids[-1] = EOS_ID         # ... but always keep EOS at the end
    return ids


def load_qa_pairs(path):
    """Read the JSON file -> list of {"question": ..., "answer": ...}."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_indices(n, val_fraction=VALIDATION_SPLIT, seed=42):
    """
    Shuffle 0..n-1 with a fixed seed and split into (train, validation) indices.
    train.py, chat.py and evaluate.py all call this, so they always agree on
    which questions the model trained on. (Same result as random_split with
    torch.Generator().manual_seed(42).)
    """
    val_size = max(1, int(n * val_fraction))
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[: n - val_size], order[n - val_size:]


class QADataset(Dataset):
    """
    A PyTorch Dataset only needs two methods:
      __len__     -> how many examples there are
      __getitem__ -> return example number `index`
    """

    def __init__(self, qa_pairs, tokenizer):
        self.qa_pairs = qa_pairs
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.qa_pairs)

    def __getitem__(self, index):
        pair = self.qa_pairs[index]
        source = text_to_ids(self.tokenizer, pair["question"])
        target = text_to_ids(self.tokenizer, pair["answer"])
        return torch.tensor(source), torch.tensor(target)


def collate_fn(batch):
    """
    Questions in one batch have different lengths, but a tensor must be
    a rectangle. pad_sequence fills the short ones with PAD (0):

        [2, 12, 7, 3]          ->  [2, 12, 7, 3, 0, 0]
        [2, 18, 7, 45, 56, 3]  ->  [2, 18, 7, 45, 56, 3]

    The model is later told to IGNORE these 0s (padding masks).
    """
    sources, targets = zip(*batch)
    sources = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    targets = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
    return sources, targets
