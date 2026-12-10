# =====================================================================
# config.py  -  ALL SETTINGS IN ONE PLACE
# =====================================================================
# Every other file imports its settings from here.
# Want a bigger model or more epochs? Change it here ONLY.
# (In the original version these numbers were typed in several files,
#  so changing one and forgetting another would break chat.py.)
# =====================================================================

import torch

# ---------- File paths ----------
DATA_PATH = "data/qa.json"                     # your Q&A pairs
TOKENIZER_PATH = "saved_model/tokenizer.json"  # saved vocabulary
MODEL_PATH = "saved_model/model.pth"           # model after the last epoch (chat uses it)
BEST_VAL_MODEL_PATH = "saved_model/best_val_model.pth"  # lowest validation loss

# ---------- Special token IDs ----------
# These 4 tokens always get the same IDs.
PAD_ID = 0   # <PAD> : filler so all sentences in a batch have equal length
UNK_ID = 1   # <UNK> : a word the model has never seen
BOS_ID = 2   # <BOS> : "Beginning Of Sentence"
EOS_ID = 3   # <EOS> : "End Of Sentence"  (tells the bot to stop talking)

# ---------- Model size ----------
EMBEDDING_DIM = 256      # length of the vector that represents each word
NUM_HEADS = 4            # attention heads (EMBEDDING_DIM must divide by this)
NUM_ENCODER_LAYERS = 3   # how many encoder blocks are stacked
NUM_DECODER_LAYERS = 3   # how many decoder blocks are stacked
DROPOUT = 0.1            # randomly switch off 10% of neurons while training
MAX_LENGTH = 128         # longest question/answer allowed (in tokens)

# ---------- Training ----------
BATCH_SIZE = 16          # Q&A pairs processed together in one step
EPOCHS = 250             # full passes over the training data
LEARNING_RATE = 0.0003   # how big each weight update is
VALIDATION_SPLIT = 0.1   # 10% of the data is held back to test the model

# ---------- Chat ----------
MAX_ANSWER_TOKENS = 100  # stop generating after this many words

# ---------- Device ----------
# Use the GPU (your RTX 3050) if available, otherwise the CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
