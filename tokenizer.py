# =====================================================================
# tokenizer.py  -  TURNS TEXT INTO NUMBERS (AND BACK)
# =====================================================================
# A neural network only understands numbers, so:
#
#   "What causes asthma?"  --encode-->  [12, 87, 534, 9]
#   [12, 87, 534, 9]       --decode-->  "what causes asthma?"
#
# This is a simple WORD-LEVEL tokenizer: every word (and every
# punctuation mark) gets its own ID number.
# =====================================================================

import re
import json

from config import PAD_ID, UNK_ID, BOS_ID, EOS_ID


class Tokenizer:

    def __init__(self):
        # The vocabulary starts with only the 4 special tokens.
        # word_to_id : "asthma" -> 534   (used for encoding)
        # id_to_word : 534 -> "asthma"   (used for decoding)
        self.word_to_id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID,
                           "<BOS>": BOS_ID, "<EOS>": EOS_ID}
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}

    # -----------------------------------------------------------------
    # Split a sentence into words.
    # "What's asthma?" -> ["what", "'", "s", "asthma", "?"]
    #   \w+       = a run of letters/digits  (a word)
    #   [^\w\s]   = a single symbol that is not a letter or a space
    # -----------------------------------------------------------------
    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    # -----------------------------------------------------------------
    # Build the vocabulary: give every NEW word the next free ID.
    # -----------------------------------------------------------------
    def build_vocab(self, texts):
        for text in texts:
            for word in self.tokenize(text):
                if word not in self.word_to_id:
                    new_id = len(self.word_to_id)
                    self.word_to_id[word] = new_id
                    self.id_to_word[new_id] = word

    # -----------------------------------------------------------------
    # Text -> list of IDs. Unknown words become <UNK> (ID 1).
    # -----------------------------------------------------------------
    def encode(self, text):
        return [self.word_to_id.get(word, UNK_ID) for word in self.tokenize(text)]

    # -----------------------------------------------------------------
    # List of IDs -> text. Stops at <EOS>, skips <PAD> and <BOS>.
    # -----------------------------------------------------------------
    def decode(self, ids):
        words = []
        for token_id in ids:
            token_id = int(token_id)
            if token_id == EOS_ID:
                break
            if token_id in (PAD_ID, BOS_ID):
                continue
            words.append(self.id_to_word.get(token_id, "<UNK>"))

        text = " ".join(words)
        # Remove the space before punctuation: "asthma ?" -> "asthma?"
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text

    # -----------------------------------------------------------------
    # Save / load the vocabulary as a JSON file.
    # chat.py MUST use the exact same vocabulary that training used.
    # -----------------------------------------------------------------
    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word_to_id, f, indent=2, ensure_ascii=False)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.word_to_id = {w: int(i) for w, i in json.load(f).items()}
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}

    @property
    def vocab_size(self):
        return len(self.word_to_id)
