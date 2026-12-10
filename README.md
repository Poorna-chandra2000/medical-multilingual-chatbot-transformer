# Medical Multilingual Chatbot: an Encoder-Decoder Transformer Built from Scratch

A medical question-answering chatbot built on an **Encoder-Decoder Transformer implemented from scratch in PyTorch**, trained on **4,000 question-answer pairs from the NIH MedQuAD dataset**. A safety layer limits answers to what the model actually learned. A multilingual layer, using two small pre-trained Hugging Face models, lets users ask in Hindi, Kannada, Tamil, Telugu and many other languages and get the answer back in their own language.

The Transformer follows *Attention Is All You Need* (Vaswani et al., 2017). Positional encoding, scaled dot-product attention, multi-head attention, masking, and the encoder and decoder layers are all implemented by hand. Only basic PyTorch layers are used (`nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout`). There is no `nn.Transformer`, no `nn.MultiheadAttention` and no pre-trained weights. All 10.25 million parameters are trained from random initialisation.

This README is written so that anyone can rebuild the project by following it. [Section 5](#5-build-it-step-by-step) walks through every source file in the order you would write it, with the actual code and a check after each step.

> **Important.** This is a student learning project, not a medical tool. A small model trained on 4,000 short answers can produce fluent, confident and wrong answers. Never use it for real health decisions; always consult a qualified health professional.

---

## Contents

1. [Results at a glance](#1-results-at-a-glance)
2. [System overview](#2-system-overview)
3. [Model architecture](#3-model-architecture)
4. [Quick start](#4-quick-start)
5. [Build it step by step](#5-build-it-step-by-step)
6. [Dataset](#6-dataset)
7. [Training run](#7-training-run)
8. [Evaluation](#8-evaluation)
9. [Machine Learning and NLP in this project](#9-machine-learning-and-nlp-in-this-project)
10. [Project structure](#10-project-structure)
11. [Configuration](#11-configuration)
12. [Engineering notes](#12-engineering-notes)
13. [Limitations](#13-limitations)
14. [Future work](#14-future-work)
15. [Credits and licences](#15-credits-and-licences)

---

## 1. Results at a glance

| Measure | Result |
|---|---|
| Questions seen in training, answered exactly | **391 / 400 (98%)**, average word-overlap F1 **0.996** |
| Questions not seen in training (validation) | 7 / 400 exact, average F1 **0.33** |
| Unseen questions refused or redirected by the safety layer | **396 / 400 (99%)** |
| Training questions routed to their own answer by the safety layer | 3,567 / 3,600 (99.1%) |
| Model size | 10,251,765 parameters |
| Training time | 250 epochs in 34 minutes on an NVIDIA RTX 3050 6 GB laptop GPU (8.2 s per epoch) |
| Answer speed | about 0.12 s per answer on the GPU |

The model learns its training answers almost perfectly but generalises poorly to diseases it never saw, which is expected from 3,600 examples and no pre-training. The safety layer turns that weakness into safe behaviour: the bot answers what it knows and refuses the rest.

---

## 2. System overview

```mermaid
flowchart TD
    U["User question<br/>(any language)"] --> D["Detect language<br/>qanastek/51-languages-classifier"]
    D --> T1["Translate to English<br/>facebook/nllb-200-distilled-600M"]
    T1 --> E{"Emergency words?"}
    E -- yes --> N["Add emergency numbers"]
    E -- no --> M
    N --> M{"Safety layer:<br/>known condition and<br/>known question type?"}
    M -- no --> R["Refuse and suggest<br/>related questions"]
    M -- yes --> X["Our Transformer<br/>generates the answer"]
    X --> T2["Translate back<br/>NLLB-200"]
    R --> T2
    T2 --> A["Answer in the<br/>user's language"]
```

Only language detection and translation use pre-trained models. Every medical answer comes from the Transformer trained in this project.

How one request flows through the code (`app.py`):

```mermaid
sequenceDiagram
    participant U as User
    participant W as app.py
    participant T as translator.py
    participant M as matcher.py
    participant X as Transformer
    U->>W: question in Hindi
    W->>T: detect language, translate to English
    T-->>W: "What is cancer?"
    W->>M: match(question)
    M-->>W: known question "What is (are) Cancer?"
    W->>X: encode once, decode word by word
    X-->>W: English answer
    W->>T: translate back to Hindi
    T-->>W: Hindi answer
    W-->>U: answer and a step-by-step table
```

---

## 3. Model architecture

### 3.1 Overall structure

```mermaid
flowchart TB
    Q["Question token IDs<br/>(B, Ls)"] --> QE["Token embedding x sqrt(256)<br/>+ positional encoding"]
    A["Answer-so-far token IDs<br/>(B, Lt)"] --> AE["Token embedding x sqrt(256)<br/>+ positional encoding<br/>(same table)"]

    subgraph ENC["Encoder layer, repeated 3 times"]
        direction TB
        ESA["Multi-head self-attention<br/>(source mask)"] --> EN1["Add and LayerNorm"]
        EN1 --> EFF["Feed-forward<br/>256 to 1024 to 256"] --> EN2["Add and LayerNorm"]
    end

    subgraph DEC["Decoder layer, repeated 3 times"]
        direction TB
        DSA["Masked multi-head self-attention<br/>(causal + padding mask)"] --> DN1["Add and LayerNorm"]
        DN1 --> DCA["Multi-head cross-attention<br/>(queries: answer, keys/values: memory)"] --> DN2["Add and LayerNorm"]
        DN2 --> DFF["Feed-forward<br/>256 to 1024 to 256"] --> DN3["Add and LayerNorm"]
    end

    QE --> ESA
    AE --> DSA
    EN2 -- "memory (B, Ls, 256)" --> DCA
    DN3 --> L["Linear 256 to 9,205"] --> S["Score for every vocabulary word<br/>(B, Lt, 9205)"]
```

Notation used throughout: `B` batch size, `Ls` question length, `Lt` answer length, `D = 256` model dimension, `H = 4` heads, `d = D / H = 64` dimension per head, `V = 9,205` vocabulary size.

### 3.2 Hyperparameters

| Setting | Value |
|---|---|
| Model dimension `D` | 256 |
| Attention heads `H` | 4 (64 dimensions each) |
| Encoder layers / decoder layers | 3 / 3 |
| Feed-forward inner size | 1,024 (4 x D) |
| Dropout | 0.1 |
| Maximum sequence length | 128 tokens |
| Vocabulary | 9,205 words (including 4 special tokens) |
| Positional encoding | fixed sine/cosine |
| Normalisation | post-norm, `LayerNorm(x + sublayer(x))`, as in the original paper |
| Embedding sharing | one embedding table for questions and answers |

### 3.3 Parameter count

| Component | Parameters | Share |
|---|---:|---:|
| Token embedding (9,205 x 256) | 2,356,480 | 23.0% |
| Encoder, 3 layers (789,760 each) | 2,369,280 | 23.1% |
| Decoder, 3 layers (1,053,440 each) | 3,160,320 | 30.8% |
| Output layer (256 x 9,205 + bias) | 2,365,685 | 23.1% |
| **Total** | **10,251,765** | 100% |

Inside one layer, multi-head attention has 263,168 parameters (four 256 x 256 projections with biases) and the feed-forward network has 525,568. The positional encoding has no trainable parameters.

---

## 4. Quick start

**Requirements:** Python 3.10 or newer. An NVIDIA GPU with a recent driver is strongly recommended; training on a CPU works but is very slow.

### 4.1 Install with uv (recommended)

```bash
git clone https://github.com/Poorna-chandra2000/medical-multilingual-chatbot-transformer.git
cd medical-multilingual-chatbot-transformer
uv sync
uv run check_gpu.py          # should print: CUDA available : True
```

On Windows, uv installs the CPU-only PyTorch from PyPI by default. `pyproject.toml` prevents this by pointing PyTorch at NVIDIA's CUDA index:

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cuda" }]

[[tool.uv.index]]
name = "pytorch-cuda"
url = "https://download.pytorch.org/whl/cu132"   # CUDA 13.2; use cu126 for older drivers
explicit = true
```

Check which CUDA version your driver supports with `nvidia-smi` (top-right corner). If a CPU-only PyTorch is already installed, run `uv sync --reinstall-package torch`.

### 4.2 Install with pip

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows; on Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt  # also points pip at the CUDA index
```

| Package | Used for |
|---|---|
| `torch` (CUDA build) | the Transformer, training and inference |
| `numpy` | required by PyTorch |
| `transformers`, `sentencepiece`, `protobuf` | language detection and translation (web demo only) |
| `gradio` | web demo only |

### 4.3 Run

Trained weights are not stored in git, so train once after cloning.

| Command | What it does |
|---|---|
| `uv run test_model.py` | walks a small batch through the model, prints every shape, checks the masks (no training needed) |
| `uv run train.py` | trains for 250 epochs (about 35 minutes on an RTX 3050) and writes `saved_model/` |
| `uv run evaluate.py` | quick evaluation on 50 seen and 50 unseen questions |
| `uv run evaluate.py --n 400 --save results.json` | full evaluation, saved to a file |
| `uv run chat.py` | command-line chatbot (type `exit` to quit) |
| `uv run app.py` | multilingual web demo at http://127.0.0.1:7860 |
| `uv run test_translator.py` | tests detection, translation and answering in several languages |
| `uv run prepare_data.py --samples 4000` | rebuilds `data/qa.json` (needs `git clone https://github.com/abachaa/MedQuAD.git` first) |

---

## 5. Build it step by step

This section rebuilds the project file by file, in the order the files depend on each other. Each step explains the idea, shows the code (copied from the source files, with long comments removed) and ends with a way to check it works.

```mermaid
flowchart LR
    subgraph P1["Part A: data"]
        C["config.py"] --> TK["tokenizer.py"] --> DS["dataset.py"]
    end
    subgraph P2["Part B: the Transformer (transformer/)"]
        E1["1 embeddings"] --> E2["2 attention"] --> E3["3 feed_forward"] --> E4["4 masks"] --> E5["5 encoder"] --> E6["6 decoder"] --> E7["7 model"]
    end
    subgraph P3["Parts C to F: use it"]
        TR["train.py"] --> CH["chat.py"] --> MA["matcher.py"] --> TL["translator.py"] --> AP["app.py"]
    end
    P1 --> P2 --> P3
```

### Part A: data

#### A1. `config.py`: every setting in one place

All other files import their settings from here, so a value is never typed twice. Four special tokens always have fixed IDs.

```python
DATA_PATH = "data/qa.json"                     # your Q&A pairs
TOKENIZER_PATH = "saved_model/tokenizer.json"  # saved vocabulary
MODEL_PATH = "saved_model/model.pth"           # model after the last epoch (chat uses it)
BEST_VAL_MODEL_PATH = "saved_model/best_val_model.pth"  # lowest validation loss

PAD_ID = 0   # <PAD> : filler so all sentences in a batch have equal length
UNK_ID = 1   # <UNK> : a word the model has never seen
BOS_ID = 2   # <BOS> : "Beginning Of Sentence"
EOS_ID = 3   # <EOS> : "End Of Sentence"  (tells the bot to stop talking)

EMBEDDING_DIM = 256      # length of the vector that represents each word
NUM_HEADS = 4            # attention heads (EMBEDDING_DIM must divide by this)
NUM_ENCODER_LAYERS = 3   # how many encoder blocks are stacked
NUM_DECODER_LAYERS = 3   # how many decoder blocks are stacked
DROPOUT = 0.1            # randomly switch off 10% of neurons while training
MAX_LENGTH = 128         # longest question/answer allowed (in tokens)

BATCH_SIZE = 16          # Q&A pairs processed together in one step
EPOCHS = 250             # full passes over the training data
LEARNING_RATE = 0.0003   # how big each weight update is
VALIDATION_SPLIT = 0.1   # 10% of the data is held back to test the model

MAX_ANSWER_TOKENS = 100  # stop generating after this many words

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

Note the last line: the GPU is used automatically when PyTorch can see one.

#### A2. `tokenizer.py`: text to numbers and back

A word-level tokenizer. It lowercases text, splits it into words and single punctuation marks with the regular expression `\w+|[^\w\s]`, and gives every new word the next free ID. Words never seen in training map to `<UNK>`. The vocabulary is saved to JSON, because `chat.py` must use exactly the same IDs as training.

```python
class Tokenizer:

    def __init__(self):
        self.word_to_id = {"<PAD>": PAD_ID, "<UNK>": UNK_ID,
                           "<BOS>": BOS_ID, "<EOS>": EOS_ID}
        self.id_to_word = {i: w for w, i in self.word_to_id.items()}

    def tokenize(self, text):
        return re.findall(r"\w+|[^\w\s]", text.lower())

    def build_vocab(self, texts):
        for text in texts:
            for word in self.tokenize(text):
                if word not in self.word_to_id:
                    new_id = len(self.word_to_id)
                    self.word_to_id[word] = new_id
                    self.id_to_word[new_id] = word

    def encode(self, text):
        return [self.word_to_id.get(word, UNK_ID) for word in self.tokenize(text)]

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
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        return text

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
```

| Token | ID | Purpose |
|---|---:|---|
| `<PAD>` | 0 | fills shorter sequences in a batch; ignored by masks and the loss |
| `<UNK>` | 1 | any word not in the vocabulary |
| `<BOS>` | 2 | start of a sequence; the decoder's first input |
| `<EOS>` | 3 | end of a sequence; generation stops here |

**Check:**

```python
from tokenizer import Tokenizer
t = Tokenizer(); t.build_vocab(["What causes asthma?"])
print(t.tokenize("What causes asthma?"))   # ['what', 'causes', 'asthma', '?']
print(t.encode("What causes flu?"))        # [4, 5, 1, 7]  ('flu' is unknown -> 1)
print(t.decode([4, 5, 6, 7, 3]))           # 'what causes asthma?'
```

#### A3. `dataset.py`: Q&A pairs to padded batches

`text_to_ids` wraps every sentence as `<BOS> ... <EOS>` and truncates it to `MAX_LENGTH`, keeping `<EOS>` at the end. Training and chat both use it, so they prepare text identically.

```python
def text_to_ids(tokenizer, text, max_length=MAX_LENGTH):
    ids = [BOS_ID] + tokenizer.encode(text) + [EOS_ID]
    ids = ids[:max_length]   # cut if too long ...
    ids[-1] = EOS_ID         # ... but always keep EOS at the end
    return ids
```

`split_indices` shuffles with a fixed seed and splits 90 / 10. `train.py`, `chat.py` and `evaluate.py` all call it, so they always agree on which questions the model trained on.

```python
def split_indices(n, val_fraction=VALIDATION_SPLIT, seed=42):
    val_size = max(1, int(n * val_fraction))
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    return order[: n - val_size], order[n - val_size:]
```

A PyTorch `Dataset` only needs `__len__` and `__getitem__`. `collate_fn` pads each batch with `<PAD>` so every row has the same length.

```python
class QADataset(Dataset):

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
```

```python
def collate_fn(batch):
    sources, targets = zip(*batch)
    sources = pad_sequence(sources, batch_first=True, padding_value=PAD_ID)
    targets = pad_sequence(targets, batch_first=True, padding_value=PAD_ID)
    return sources, targets
```

```text
before padding        after collate_fn (batch of 3)
[2, 41, 9, 3]         [2, 41,  9,  3,  0,  0]
[2, 88, 9, 7, 64, 3]  [2, 88,  9,  7, 64,  3]
[2, 19, 3]            [2, 19,  3,  0,  0,  0]
```

### Part B: the Transformer (`transformer/`)

One file per idea. Shapes in the comments use `B`, `L`, `D`, `H`, `d` as defined in [section 3](#3-model-architecture).

#### B1. `embeddings.py`: token embedding plus positional encoding

Attention has no built-in notion of word order: "what causes asthma" and "asthma causes what" would look identical. So a fixed position signal is added to each word vector:

```text
PE(pos, 2i)   = sin(pos / 10000^(2i / D))
PE(pos, 2i+1) = cos(pos / 10000^(2i / D))

x = Embedding(ids) * sqrt(D) + PE[0 : L]        (B, L) -> (B, L, D)
```

The table is built once and stored with `register_buffer`, so it is saved with the model and moved to the GPU, but never trained.

```python
class PositionalEncoding(nn.Module):

    def __init__(self, embedding_dim, max_length):
        super().__init__()

        position = torch.arange(max_length).unsqueeze(1)          # (max_length, 1)
        speed = torch.exp(torch.arange(0, embedding_dim, 2)
                          * (-math.log(10000.0) / embedding_dim))  # (D/2,)

        pe = torch.zeros(max_length, embedding_dim)
        pe[:, 0::2] = torch.sin(position * speed)
        pe[:, 1::2] = torch.cos(position * speed)

        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[: x.shape[1]]
```

The word vectors are scaled by `sqrt(D)` so they are not drowned out by the position signal. The `<PAD>` row of the embedding table stays at zero.

```python
class TransformerEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim, max_length, dropout):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.token_embedding = nn.Embedding(vocab_size, embedding_dim,
                                            padding_idx=PAD_ID)
        self.positional_encoding = PositionalEncoding(embedding_dim, max_length)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        x = self.token_embedding(ids) * math.sqrt(self.embedding_dim)
        x = self.positional_encoding(x)
        return self.dropout(x)
```

#### B2. `attention.py`: scaled dot-product and multi-head attention

The core formula, on its own so it is easy to study:

```text
Attention(Q, K, V) = softmax( Q K^T / sqrt(d) + mask ) V
```

Blocked positions are filled with the most negative number the current data type can hold (`torch.finfo(dtype).min`), so their weight after softmax is zero. A fixed value such as `-1e9` overflows in 16-bit mixed precision and crashes.

```python
def scaled_dot_product_attention(Q, K, V, mask=None, dropout=None):
    d = Q.shape[-1]

    scores = Q @ K.transpose(-2, -1) / math.sqrt(d)

    if mask is not None:
        scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)

    weights = torch.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)

    return weights @ V, weights
```

Multi-head attention projects the inputs into queries, keys and values, splits them into 4 heads of 64 dimensions, runs attention in every head in parallel, and joins the heads back together:

```text
(B, L, 256) --split_heads--> (B, 4, L, 64) --attention--> (B, 4, Lq, 64) --join_heads--> (B, Lq, 256)
```

```python
class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        assert embedding_dim % num_heads == 0, "embedding_dim must divide by num_heads"

        self.num_heads = num_heads
        self.head_dim = embedding_dim // num_heads           # d = 128 / 4 = 32

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)
        self.out = nn.Linear(embedding_dim, embedding_dim)
        self.dropout = nn.Dropout(dropout)

        self.attention_weights = None

    def split_heads(self, x):
        B, L, D = x.shape
        return x.view(B, L, self.num_heads, self.head_dim).transpose(1, 2)

    def join_heads(self, x):
        B, H, L, d = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * d)

    def forward(self, query_input, key_value_input, mask=None):
        Q = self.split_heads(self.query(query_input))        # (B, H, Lq, d)
        K = self.split_heads(self.key(key_value_input))      # (B, H, Lk, d)
        V = self.split_heads(self.value(key_value_input))    # (B, H, Lk, d)

        output, weights = scaled_dot_product_attention(Q, K, V, mask, self.dropout)
        self.attention_weights = weights.detach()

        return self.out(self.join_heads(output))              # (B, Lq, D)
```

The same class provides all three attentions in the model:

| Attention | Query from | Key and value from | Mask |
|---|---|---|---|
| Encoder self-attention | question | question | source padding |
| Decoder masked self-attention | answer | answer | causal + target padding |
| Decoder cross-attention | answer | encoder memory | source padding |

#### B3. `feed_forward.py`: the position-wise network

Applied to every position on its own, after attention has mixed information between positions: `FFN(x) = W2 Dropout(ReLU(W1 x + b1)) + b2`, with sizes 256 to 1,024 to 256.

```python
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
```

#### B4. `masks.py`: what attention must not see

Masks use `True` for blocked positions. The source mask hides padding in the question. The target mask hides padding and also every future word, so the decoder cannot copy the next word during training.

```text
causal mask for Lt = 4  (True = blocked)
   F T T T      word 1 sees: 1
   F F T T      word 2 sees: 1 2
   F F F T      word 3 sees: 1 2 3
   F F F F      word 4 sees: 1 2 3 4
```

The extra size-1 dimensions let a mask broadcast over every head and every query position.

```python
def make_source_mask(source):
    return (source == PAD_ID)[:, None, None, :]
```

```python
def make_causal_mask(length, device=None):
    return torch.triu(torch.ones(length, length, dtype=torch.bool, device=device),
                      diagonal=1)
```

```python
def make_target_mask(target):
    causal = make_causal_mask(target.shape[1], target.device)    # (Lt, Lt)
    padding = (target == PAD_ID)[:, None, None, :]                # (B, 1, 1, Lt)
    return causal[None, None, :, :] | padding                     # (B, 1, Lt, Lt)
```

#### B5. `encoder.py`: understand the question

Each encoder layer has two sub-layers, each wrapped in a residual connection followed by layer normalisation ("Add & Norm"):

```text
x = LayerNorm(x + Dropout(SelfAttention(x, x, source_mask)))
x = LayerNorm(x + Dropout(FFN(x)))
```

The residual keeps the original information and helps gradients flow through stacked layers; layer normalisation keeps the values in a stable range. Three layers are stacked with `nn.ModuleList`. The output is called the memory.

```python
class EncoderLayer(nn.Module):

    def __init__(self, embedding_dim, num_heads, dropout):
        super().__init__()
        self.self_attention = MultiHeadAttention(embedding_dim, num_heads, dropout)
        self.feed_forward = FeedForward(embedding_dim, dropout)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, source_mask):
        x = self.norm1(x + self.dropout(self.self_attention(x, x, source_mask)))
        x = self.norm2(x + self.dropout(self.feed_forward(x)))
        return x
```

```python
class Encoder(nn.Module):

    def __init__(self, num_layers, embedding_dim, num_heads, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(embedding_dim, num_heads, dropout) for _ in range(num_layers)])

    def forward(self, x, source_mask):
        for layer in self.layers:      # output of one layer feeds the next
            x = layer(x, source_mask)
        return x
```

#### B6. `decoder.py`: write the answer

Each decoder layer has three sub-layers. Cross-attention is the bridge between question and answer: its queries come from the answer, and its keys and values come from the encoder memory.

```text
y = LayerNorm(y + Dropout(SelfAttention(y, y, target_mask)))          masked
y = LayerNorm(y + Dropout(CrossAttention(y, memory, source_mask)))    answer looks at question
y = LayerNorm(y + Dropout(FFN(y)))
```

```python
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
        x = self.norm1(x + self.dropout(self.self_attention(x, x, target_mask)))
        x = self.norm2(x + self.dropout(self.cross_attention(x, memory, source_mask)))
        x = self.norm3(x + self.dropout(self.feed_forward(x)))
        return x
```

```python
class Decoder(nn.Module):

    def __init__(self, num_layers, embedding_dim, num_heads, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
            [DecoderLayer(embedding_dim, num_heads, dropout) for _ in range(num_layers)])

    def forward(self, x, memory, target_mask, source_mask):
        for layer in self.layers:
            x = layer(x, memory, target_mask, source_mask)
        return x
```

#### B7. `model.py`: wire it all together

This file adds nothing new. It connects the embedding, the masks, the encoder and the decoder, and adds the final linear layer that turns each 256-dimensional vector into a score for every vocabulary word. `encode` and `decode` are separate methods so that at chat time the encoder runs once per question.

```python
class MedicalTransformer(nn.Module):

    def __init__(self, vocab_size, embedding_dim, num_heads,
                 num_encoder_layers, num_decoder_layers,
                 max_length, dropout=0.1):
        super().__init__()

        self.embedding = TransformerEmbedding(vocab_size, embedding_dim,
                                              max_length, dropout)
        self.encoder = Encoder(num_encoder_layers, embedding_dim, num_heads, dropout)
        self.decoder = Decoder(num_decoder_layers, embedding_dim, num_heads, dropout)

        self.output_layer = nn.Linear(embedding_dim, vocab_size)

    def encode(self, source):
        source_mask = make_source_mask(source)
        memory = self.encoder(self.embedding(source), source_mask)
        return memory, source_mask

    def decode(self, target, memory, source_mask):
        target_mask = make_target_mask(target)
        x = self.decoder(self.embedding(target), memory, target_mask, source_mask)
        return self.output_layer(x)

    def forward(self, source, target):
        memory, source_mask = self.encode(source)
        return self.decode(target, memory, source_mask)
```

`transformer/__init__.py` contains one line, `from .model import MedicalTransformer`, so other files can write `from transformer import MedicalTransformer`.

**Check:** `uv run test_model.py` runs a small batch through steps 1 to 7 and prints every shape:

```text
STEP     WHAT                       SHAPE            MEANING
input    question ids               (2, 6)           (B, Ls)
1        embedded question          (2, 6, 128)      (B, Ls, D) one vector per word
2        split into heads           (2, 4, 6, 32)    (B, H, Ls, d)
2        attention weights          (2, 4, 6, 6)     (B, H, Lq, Lk) who looks at whom
4        target mask                (2, 1, 5, 5)     (B, 1, Lt, Lt) blocks <PAD> + future
5        encoder memory             (2, 6, 128)      (B, Ls, D) understood question
7        final scores               (2, 5, 50)       (B, Lt, vocab) score per word
```

(The test uses `D = 128` and a 50-word vocabulary to keep the printout small.) It also checks that changing a future word leaves earlier predictions unchanged, that adding padding leaves the output unchanged, and that every row of attention weights sums to 1.

### Part C: training (`train.py`)

#### C1. Teacher forcing

The decoder receives the correct answer shifted right by one token and must predict the next token at every position, all in one forward pass:

```text
target           <BOS> asthma is a lung disease . <EOS>
decoder input    <BOS> asthma is a lung disease .           target[:, :-1]
expected output        asthma is a lung disease . <EOS>     target[:, 1:]
```

The loss is the average cross-entropy over non-padding positions, `loss = -(1/N) * sum_t log P(y_t | y_<t, question)`. On the GPU the forward pass runs inside `torch.autocast` (bfloat16 mixed precision).

```python
def run_one_batch(model, source, target, criterion):
    source = source.to(config.DEVICE, non_blocking=True)
    target = target.to(config.DEVICE, non_blocking=True)

    decoder_input = target[:, :-1]
    expected_output = target[:, 1:]

    with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=USE_GPU):
        logits = model(source, decoder_input)       # (batch, length, vocab_size)

        return criterion(
            logits.reshape(-1, logits.shape[-1]).float(),
            expected_output.reshape(-1),
        )
```

#### C2. Model, loss and optimiser

The model settings are stored with the weights, so `chat.py` can always rebuild exactly the architecture that was trained.

```python
model_settings = dict(
    vocab_size=tokenizer.vocab_size,
    embedding_dim=config.EMBEDDING_DIM,
    num_heads=config.NUM_HEADS,
    num_encoder_layers=config.NUM_ENCODER_LAYERS,
    num_decoder_layers=config.NUM_DECODER_LAYERS,
    max_length=config.MAX_LENGTH,
    dropout=config.DROPOUT,
)
model = MedicalTransformer(**model_settings).to(config.DEVICE)

num_params = sum(p.numel() for p in model.parameters())
print(f"Model parameters: {num_params:,}")

criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_ID)
optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

scaler = torch.amp.GradScaler("cuda", enabled=USE_GPU and AMP_DTYPE == torch.float16)
```

#### C3. The training loop

```mermaid
flowchart LR
    B["Next batch"] --> Z["1. zero_grad"] --> F["2. forward + loss<br/>(teacher forcing)"] --> BK["3. backward"] --> CL["4. clip gradients<br/>to norm 1.0"] --> ST["5. AdamW step"] --> B
```

After every epoch the model is measured on the validation set with dropout switched off. `model.pth` is saved after every epoch (chat uses the final one); `best_val_model.pth` keeps the epoch with the lowest validation loss for reporting.

```python
for epoch in range(1, config.EPOCHS + 1):
    start = time.time()

    model.train()          # switch dropout ON
    train_loss, used, skipped = 0.0, 0, 0
    for source, target in train_loader:
        optimizer.zero_grad(set_to_none=True)                   # 1. clear old gradients
        loss = run_one_batch(model, source, target, criterion)  # 2. forward + loss
        if not torch.isfinite(loss):                            # safety net: never learn
            skipped += 1                                        # from an inf/NaN loss
            continue
        scaler.scale(loss).backward()                           # 3. compute gradients
        scaler.unscale_(optimizer)                              #    (undo the scaling first)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # 4. limit huge gradients
        scaler.step(optimizer)                                  # 5. update weights
        scaler.update()
        train_loss += loss.item()
        used += 1
    train_loss /= max(used, 1)

    model.eval()           # switch dropout OFF
    val_loss = 0.0
    with torch.no_grad():  # no gradients needed -> faster, less memory
        for source, target in val_loader:
            val_loss += run_one_batch(model, source, target, criterion).item()
    val_loss /= len(val_loader)

    seconds = time.time() - start
    message = (f"Epoch {epoch:3d}/{config.EPOCHS} | train loss {train_loss:.4f} | "
               f"val loss {val_loss:.4f} | {seconds:5.1f}s")
    if skipped:
        message += f" | skipped {skipped} bad batches"

    checkpoint = {"model_state": model.state_dict(), "settings": model_settings}

    torch.save(checkpoint, config.MODEL_PATH)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(checkpoint, config.BEST_VAL_MODEL_PATH)
        message += "  <- best val"

    print(message)
```

**Check:** `uv run train.py` should start like this, with the training loss falling every epoch:

```text
Training device: GPU  ->  NVIDIA GeForce RTX 3050 6GB Laptop GPU (6.0 GB)
PyTorch 2.15.0+cu132, CUDA 13.2, mixed precision: bfloat16
Q&A pairs: 4000
Vocabulary size: 9205
Model parameters: 10,251,765
Training on 3600 pairs, validating on 400

Epoch   1/250 | train loss 5.6251 | val loss 4.8688 |   8.6s  <- best val
```

### Part D: answering (`chat.py`)

#### D1. Load the trained model

```python
def load_chatbot():
    tokenizer = Tokenizer()
    tokenizer.load(config.TOKENIZER_PATH)

    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE,
                            weights_only=True)

    model = MedicalTransformer(**checkpoint["settings"]).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()   # dropout OFF

    return tokenizer, model
```

#### D2. Greedy decoding

There is no correct answer to copy at chat time, so the decoder writes one word at a time. It starts from `<BOS>`, takes the highest-scoring word at the last position, appends it, and repeats until it predicts `<EOS>`. The encoder runs once; only the decoder runs at each step.

```python
@torch.no_grad()   # no training here, so no gradients needed
def generate_answer(question, tokenizer, model):

    source_ids = text_to_ids(tokenizer, question)
    source = torch.tensor([source_ids], device=config.DEVICE)   # shape (1, len)

    memory, source_mask = model.encode(source)

    answer_ids = [config.BOS_ID]

    max_steps = min(config.MAX_ANSWER_TOKENS, config.MAX_LENGTH - 1)

    for _ in range(max_steps):
        target = torch.tensor([answer_ids], device=config.DEVICE)

        logits = model.decode(target, memory, source_mask)   # (1, current_len, vocab_size)

        next_id = logits[0, -1].argmax().item()

        if next_id == config.EOS_ID:          # model says "I'm done"
            break
        answer_ids.append(next_id)

    return tokenizer.decode(answer_ids[1:])
```

### Part E: the safety layer (`matcher.py`, `chat.py`)

A generative model always produces some output, even about topics it never learned. For a medical bot that is the most dangerous failure, so the Transformer only answers questions it was trained on.

```mermaid
flowchart TD
    Q["English question"] --> W["Lowercase, singular forms,<br/>expand abbreviations (uti, copd, flu ...)"]
    W --> S["Score every known condition:<br/>coverage = share of the condition name's<br/>IDF weight found in the question"]
    S --> C{"Best coverage<br/>at least 0.8?"}
    C -- no --> R["Refuse and suggest up to 3<br/>related known questions"]
    C -- yes --> T["Detect the question type, after<br/>removing the condition's own words"]
    T --> K{"Is that question type<br/>known for this condition?"}
    K -- yes --> A["The Transformer answers<br/>that training question"]
    K -- no --> R2["Refuse and list the questions<br/>known for this condition"]
```

1. **Condition names.** MedQuAD questions follow fixed templates ("What are the symptoms of X?", "Is X inherited?" and so on), so the condition name X can be cut out of each training question exactly.

```python
def condition_of(question):
    q = question.strip().rstrip("?").strip()
    for t in TEMPLATES:
        m = re.fullmatch(t, q, flags=re.IGNORECASE)
        if m:
            q = m.group(1)
            break
    return " ".join(sorted({w for w in words(q) if w not in FILLER}))
```

2. **IDF weighting.** Rare, specific words ("acromegaly") count far more than common ones ("syndrome", "type"): `idf(w) = log((1 + N) / (1 + df(w))) + 1`. A condition matches only if the question contains at least 80% of its name's weight, so "rheumatic fever" matches "what causes rheumatic fever" while "I have fever" does not.
3. **Question type.** Patterns detect the kind of question (symptoms, treatment, causes, inheritance and so on), after removing the condition's own words, so "hereditary pancreatitis" is not mistaken for a question about inheritance.

```python
def match(self, text):
    text = text + " " + " ".join(ALIASES[w] for w in words(text) if w in ALIASES)
    user = set(words(text)) - FILLER

    scored = []
    for name, ws in self.names.items():
        hit = ws & user
        if not hit:
            continue
        coverage = self._weight(hit) / self._weight(ws)
        precision = self._weight(hit) / max(self._weight(user), 1e-9)
        distinctive = max(self.idf.get(w, 1.0) for w in hit) > self.common_idf
        if coverage >= SUGGEST_THRESHOLD:
            scored.append((coverage, precision, distinctive, name))
    scored.sort(reverse=True)

    def questions_about(name):
        qs = self.conditions[name]
        first = qs.get("information") or next(iter(qs.values()))
        return [first["question"]] + [p["question"] for p in qs.values() if p is not first]

    suggestions = [questions_about(name)[0]
                   for c, _, distinctive, name in scored if distinctive or c >= ANSWER_THRESHOLD][:3]

    if not scored or scored[0][0] < ANSWER_THRESHOLD:
        return None, suggestions                 # condition not recognised

    name = scored[0][3]
    rest = " ".join(w for w in words(text) if w not in self.names[name])
    wanted = question_type(rest)
    known = self.conditions[name]

    if wanted is None:                           # e.g. "I have a headache"
        wanted = "information"                   #  -> the general "what is it" answer
    if wanted in known:
        return known[wanted], suggestions

    return None, questions_about(name)[:3]
```

4. **Training questions only.** The model never learned the 400 validation questions, so the matcher is built from the training split.

```python
def build_matcher():
    pairs = load_qa_pairs(config.DATA_PATH)
    train_idx, _ = split_indices(len(pairs))
    return QuestionMatcher([pairs[i] for i in train_idx])
```

`chat.py` puts it together. Messages that mention an emergency ("chest pain", "can't breathe", "suicide" and similar) first show emergency contacts (India: 112, ambulance 108, Tele-MANAS 14416).

```python
def reply(question, tokenizer, model, matcher):
    lines = []
    if any(w in question.lower() for w in EMERGENCY_WORDS):
        lines.append(EMERGENCY_NOTE + "\n")

    pair, suggestions = matcher.match(question)

    if pair is None:
        lines.append("Sorry, I don't have reliable information about that in my data,\n"
                     "so I won't guess. Please ask a doctor or another qualified health professional.")
        if suggestions:
            lines.append("\nQuestions I can answer that might be related:")
            lines += [f"  - {q}" for q in suggestions]
        return "\n".join(lines)

    if not same_question(question, pair["question"]):
        lines.append(f"(Answering: {pair['question']})")
    lines.append(generate_answer(pair["question"], tokenizer, model))
    return "\n".join(lines)
```

**Check:** `uv run chat.py`

```text
You: Is neurofibromatosis type 1 inherited?
Chatbot: neurofibromatosis type 1 ( nf1 ) is inherited in an autosomal dominant manner.
this means that a person only needs a change ( mutation ) in one copy of the responsible
gene in each cell to have a genetic predisposition to the tumors associated with nf1.

You: I have fever what to do
Chatbot: Sorry, I don't have reliable information about that in my data,
so I won't guess. Please ask a doctor or another qualified health professional.

Questions I can answer that might be related:
  - What are the symptoms of Typhoid Fever?
  - What is (are) Rheumatic Fever?
  - What are the symptoms of Q Fever?
```

### Part F: multilingual layer and web demo

#### F1. `translator.py`: detect and translate

Two small pre-trained models from Hugging Face wrap the English-only Transformer:

| Model | Task | Parameters | GPU memory (bfloat16) | Licence |
|---|---|---:|---:|---|
| [`qanastek/51-languages-classifier`](https://huggingface.co/qanastek/51-languages-classifier) | language identification (XLM-RoBERTa) | 278M | about 0.5 GB | CC BY 4.0 |
| [`facebook/nllb-200-distilled-600M`](https://huggingface.co/facebook/nllb-200-distilled-600M) | machine translation, 200 languages | 600M | about 1.2 GB | CC BY-NC 4.0 |
| Our Transformer | medical answers | 10M | about 0.04 GB | |

The detector returns a label such as `kn-IN`, which a lookup table maps to an NLLB language code such as `kan_Knda`. Short plain-ASCII questions that the detector assigns to a non-Latin-script language, or classifies with low confidence, are treated as English.

```python
@torch.no_grad()
def detect(self, text):
    inputs = self.det_tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
    probs = torch.softmax(self.det_model(**inputs).logits[0].float(), dim=-1)
    conf, idx = probs.max(dim=-1)
    label = self.det_model.config.id2label[idx.item()]
    code, name = DETECTED.get(label, (ENGLISH, "English"))

    plain_ascii = all(ord(ch) < 128 for ch in text)
    if plain_ascii and (not code.endswith("_Latn") or conf.item() < 0.6):
        return ENGLISH, "English", conf.item()
    return code, name, conf.item()
```

NLLB is told the source language through `tokenizer.src_lang` and the target language through `forced_bos_token_id`, the first token it must generate. Text is translated line by line with beam search.

```python
@torch.no_grad()
def translate(self, text, src, tgt):
    if src == tgt or not text.strip():
        return text
    out = []
    for line in text.split("\n"):
        if not line.strip():
            out.append(line)
            continue
        self.tokenizer.src_lang = src
        inputs = self.tokenizer(line, return_tensors="pt", truncation=True, max_length=400).to(self.device)
        tokens = self.model.generate(
            **inputs,
            forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(tgt),   # start in the target language
            max_new_tokens=300, num_beams=4,
        )
        out.append(self.tokenizer.batch_decode(tokens, skip_special_tokens=True)[0])
    return "\n".join(out)
```

The model's raw output is lowercase with spaces around punctuation, so `tidy` makes it readable before it is shown or translated:

```python
def tidy(text):
    t = re.sub(r"\s+([.,;:!?%)])", r"\1", text)          # no space before . , ) etc.
    t = re.sub(r"([(])\s+", r"\1", t)                     # no space after (
    t = re.sub(r"(\w)\s+-\s+(\w)", r"\1-\2", t)           # "x - linked" -> "x-linked"
    t = re.sub(r"(\d),\s+(\d{3})\b", r"\1,\2", t)         # "32, 000" -> "32,000"
    t = re.sub(r"\s+'\s+", "'", t)                        # "child ' s" -> "child's"
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t
```

The first run downloads about 3.5 GB of model files, which are cached afterwards.

#### F2. `app.py`: the web page

A simple Gradio page: a question box, a language dropdown (auto-detect, or a fixed language including ones the detector does not cover, such as Marathi, Gujarati, Punjabi and Odia), the answer, and a table showing every step of the pipeline. The core of it:

```python
def ask(question, language):
    question = (question or "").strip()
    if not question:
        return "Please type a question.", ""

    if language == "Auto-detect":
        lang_code, lang_name, conf = translator.detect(question)
        detected = f"{lang_name} (auto-detected, {conf:.0%} confident)"
    else:
        lang_code, lang_name = LANGUAGES[language], language
        detected = f"{lang_name} (chosen)"

    english_q = translator.to_english(question, lang_code)

    parts = []
    if any(w in english_q.lower() for w in EMERGENCY_WORDS):
        parts.append(EMERGENCY_NOTE.replace("\n", " "))

    pair, suggestions = matcher.match(english_q)
    if pair is None:
        parts.append(REFUSAL)
        matched = "No match in the training data → the bot refuses instead of guessing"
        if suggestions:
            matched += "<br>Related questions it can answer: " + "; ".join(suggestions)
    else:
        parts.append(tidy(generate_answer(pair["question"], tokenizer, model)))
        matched = pair["question"] + ("" if same_question(english_q, pair["question"]) else "  (closest known question)")
    english_answer = "\n".join(parts)

    final = translator.from_english(english_answer, lang_code)

    steps = (
        f"| Step | Result |\n|---|---|\n"
        f"| 1. Language | {detected} |\n"
        f"| 2. Question in English (NLLB-200) | {english_q} |\n"
        f"| 3. Safety check: matched question | {matched} |\n"
        f"| 4. Our Transformer's answer (English) | {english_answer.replace(chr(10), '<br>')} |\n"
        f"| 5. Answer in {lang_name} (NLLB-200) | {final.replace(chr(10), '<br>')} |\n"
    )
    return final, steps
```

**Check:** `uv run app.py` opens http://127.0.0.1:7860. Results on the RTX 3050:

| Question typed | Detected | Translated to English | Result |
|---|---|---|---|
| कैंसर क्या है? | Hindi, 100% | What is cancer? | answered, translated back to Hindi |
| ಕ್ಯಾನ್ಸರ್ ಎಂದರೇನು? | Kannada, 100% | What is cancer? | answered, translated back to Kannada |
| புற்றுநோய் என்றால் என்ன? | Tamil, 100% | What is cancer? | answered, translated back to Tamil |
| క్యాన్సర్ అంటే ఏమిటి? | Telugu, 100% | What is cancer? | answered, translated back to Telugu |
| मुझे सीने में दर्द है | Hindi, 100% | I have chest pain. | emergency numbers, then the chest-pain answer |
| ನನಗೆ ಜ್ವರ ಇದೆ, ಏನು ಮಾಡಬೇಕು? | Kannada, 100% | I have a fever, what should I do? | refused: not in the training data |

---

## 6. Dataset

[MedQuAD](https://github.com/abachaa/MedQuAD) (Ben Abacha and Demner-Fushman, 2019) contains medical question-answer pairs written by US National Institutes of Health websites. Collections 10 to 12 had their answers removed for copyright reasons, so only collections 1 to 9 are used. `prepare_data.py` builds `data/qa.json`:

```mermaid
flowchart LR
    A["MedQuAD XML<br/>collections 1-9<br/>16,407 pairs"] --> B["Remove link lists, tables,<br/>boilerplate, duplicates;<br/>keep first 1-3 sentences"]
    B --> C["10,358<br/>usable pairs"] --> D["Shuffle, seed 42<br/>keep 4,000"]
    D --> E["3,600 training"]
    D --> F["400 validation"]
```

The answer-shortening step from `prepare_data.py`:

```python
def short_answer(raw):
    text = " ".join(html.unescape(raw).split())
    text = re.sub(r"^(Key Points|Summary)\s*:?\s*", "", text)
    text = re.sub(r"^[^.?!]{3,150}\?\s+", "", text)

    sentences = re.split(r"(?<=[.!])\s+(?=[A-Z])", text)
    kept, words = [], 0
    for s in sentences:
        n = len(s.split())
        if kept and words + n > 55:
            break
        kept.append(s)
        words += n
        if words >= 22:          # one or two good sentences are enough
            break
    answer = " ".join(kept).strip()

    n = len(answer.split())
    if n < 8 or n > 60:
        return None
    if answer.endswith(":") or answer[-1] not in ".!" or answer.startswith("-") or " - " in answer:
        return None
    if any(p in answer for p in BAD_PHRASES):
        return None
    if answer.count("(") != answer.count(")"):
        return None
    return answer
```

| | |
|---|---|
| Pairs | 4,000 |
| Vocabulary | 9,205 words |
| Answer length | median 29 words (37 tokens), maximum 59 words (99 tokens) |
| Question length | median 11 tokens, maximum 30 |
| Question types | 13 |

| Question type | Pairs | | Source | Pairs |
|---|---:|---|---|---:|
| information ("What is (are) X?") | 1,293 | | Genetics Home Reference (GHR) | 1,464 |
| inheritance | 494 | | GARD (rare diseases) | 1,309 |
| genetic changes | 409 | | MedlinePlus health topics | 307 |
| treatment | 401 | | NINDS | 243 |
| frequency | 397 | | NIDDK | 199 |
| symptoms | 251 | | NHLBI | 192 |
| causes | 231 | | National Cancer Institute | 127 |
| exams and tests | 218 | | CDC | 86 |
| outlook | 117 | | NIH Senior Health | 73 |
| susceptibility | 97 | | | |
| prevention | 60 | | | |
| considerations | 27 | | | |
| complications | 5 | | | |

Example record (only `question` and `answer` are used for training):

```json
{
  "question": "Is hypochondroplasia inherited?",
  "answer": "Hypochondroplasia is inherited in an autosomal dominant pattern, which means one copy of the altered gene in each cell is sufficient to cause the disorder.",
  "qtype": "inheritance",
  "source": "GHR"
}
```

---

## 7. Training run

| Item | Setting |
|---|---|
| Optimiser | AdamW, learning rate 3 x 10^-4 |
| Batch size | 16 (225 batches per epoch) |
| Epochs | 250 |
| Gradient clipping | global norm 1.0 |
| Precision | bfloat16 mixed precision on the GPU; float32 on CPU |
| Hardware | NVIDIA RTX 3050 6 GB laptop GPU, 8.2 s per epoch, 34 minutes in total |

| Epoch | Train loss | Validation loss |
|---:|---:|---:|
| 1 | 5.625 | 4.869 |
| 5 | 3.458 | 3.922 |
| **10** | 2.507 | **3.693 (lowest)** |
| 25 | 0.909 | 4.264 |
| 50 | 0.351 | 5.396 |
| 100 | 0.169 | 6.240 |
| 150 | 0.119 | 6.747 |
| 200 | 0.092 | 7.009 |
| 250 | **0.075** | 7.140 |

Full log: `train_log.txt`. Training loss falls steadily while validation loss is lowest at epoch 10 and then rises: the model memorises its training answers instead of generalising to new diseases. The validation questions are about different diseases from the training questions, so the best-validation model is undertrained for answering training questions. The chatbot therefore uses the final model, and the safety layer stops it answering anything it did not learn.

---

## 8. Evaluation

`evaluate.py` compares the model's answers with the NIH reference answers.

- **Word-overlap F1:** precision `P` and recall `R` over the words of the generated and reference answers, `F1 = 2PR / (P + R)`. 1.00 means the same words; 0.00 means none in common.
- **Exact:** F1 above 0.95 (the same answer, allowing minor tokenisation differences).

```python
def f1(prediction, truth):
    p, t = words(prediction), words(truth)
    common = sum(min(p.count(w), t.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)
```

### 8.1 Seen and unseen questions

Measured on 400 training questions and all 400 validation questions (`uv run evaluate.py --n 400 --save results.json`):

| | Seen (training) | Unseen (validation) |
|---|---:|---:|
| Average word-overlap F1 | 0.996 | 0.325 |
| Exact answers | 391 / 400 (97.8%) | 7 / 400 (1.8%) |
| Time per answer | 119 ms | 107 ms |

### 8.2 By question type (average F1)

| Question type | Seen | Unseen |
|---|---:|---:|
| information | 0.997 | 0.285 |
| inheritance | 1.000 | **0.491** |
| genetic changes | 1.000 | 0.405 |
| treatment | 0.994 | **0.220** |
| frequency | 1.000 | 0.380 |
| exams and tests | 0.999 | 0.268 |
| causes | 0.988 | 0.268 |
| symptoms | 0.975 | 0.271 |
| outlook | 0.987 | 0.363 |

On unseen questions the model does best where answers follow a template ("... is inherited in an autosomal recessive pattern", "Mutations in the ... gene cause ...") and worst where every disease has a different answer (treatment). It often produces the right sentence pattern with the wrong disease or gene, for example naming the ALS2 gene instead of SLC29A3 for histiocytosis-lymphadenopathy plus syndrome. That fluent-but-false behaviour is why the safety layer exists.

### 8.3 Safety layer

| | Result |
|---|---|
| Training questions routed to their own answer | 3,567 / 3,600 (99.1%) |
| Unseen validation questions refused or redirected | 396 / 400 (99%) |

The few training misses are near-duplicate questions (the same condition and question type, written slightly differently), which resolve to a sibling question, and a handful of CDC questions that do not follow MedQuAD's usual templates.

---

## 9. Machine Learning and NLP in this project

| Area | Concept | Where |
|---|---|---|
| Machine Learning | Supervised learning on 3,600 labelled question-answer pairs | `train.py`, `data/qa.json` |
| Machine Learning | Deep neural network trained from random initialisation (10.25M parameters) | `transformer/` |
| Machine Learning | Cross-entropy loss, backpropagation, AdamW, gradient clipping | `train.py` |
| Machine Learning | Train / validation split, overfitting analysis, checkpoint selection | `train.py`, `train_log.txt` |
| Machine Learning | Quantitative evaluation: word-overlap F1, exact match, per-type breakdown | `evaluate.py`, `results.json` |
| Machine Learning | GPU training with bfloat16 mixed precision | `train.py` |
| Both | The Transformer architecture: embeddings, attention, teacher forcing | `transformer/`, `train.py` |
| NLP | Tokenization, vocabulary, special tokens, padding | `tokenizer.py`, `dataset.py` |
| NLP | Sequence-to-sequence question answering with cross-attention | `transformer/decoder.py` |
| NLP | Language generation: next-token prediction, greedy decoding | `chat.py` |
| NLP | Text cleaning and normalisation of the source corpus | `prepare_data.py`, `translator.tidy` |
| NLP | Information retrieval: TF-IDF-weighted question matching | `matcher.py` |
| NLP | Language identification and machine translation | `translator.py`, `app.py` |

---

## 10. Project structure

```text
medical-multilingual-chatbot-transformer/
|
|-- config.py              all settings: paths, special tokens, model size, training
|-- tokenizer.py           word-level tokenizer: text <-> IDs
|-- dataset.py             Q&A pairs -> padded batches; shared train/validation split
|
|-- transformer/           the model, one idea per file
|   |-- embeddings.py      Step 1  token embedding + sinusoidal positional encoding
|   |-- attention.py       Step 2  scaled dot-product and multi-head attention
|   |-- feed_forward.py    Step 3  position-wise feed-forward network
|   |-- masks.py           Step 4  padding and causal masks
|   |-- encoder.py         Step 5  encoder layer and stack
|   |-- decoder.py         Step 6  decoder layer and stack (with cross-attention)
|   |-- model.py           Step 7  MedicalTransformer: wires steps 1-6
|   `-- __init__.py
|
|-- train.py               training loop: teacher forcing, AdamW, bfloat16, checkpoints
|-- matcher.py             safety layer: question matching against training questions
|-- chat.py                command-line chatbot: safety layer + greedy decoding
|-- evaluate.py            F1 / exact-match evaluation on seen and unseen questions
|-- translator.py          language detection + NLLB-200 translation
|-- app.py                 multilingual web demo (Gradio)
|
|-- test_model.py          prints every tensor shape, checks the masks
|-- test_translator.py     tests the multilingual pipeline without the web page
|-- check_gpu.py           checks that PyTorch can use the GPU
|-- prepare_data.py        rebuilds data/qa.json from MedQuAD
|
|-- data/qa.json           4,000 medical question-answer pairs
|-- saved_model/           created by train.py (weights are not in git)
|-- results.json           evaluation results quoted in this README
|-- train_log.txt          full 250-epoch training log
|-- Medical_Transformer_Chatbot.pptx   project presentation
|-- old_versions/          earlier single-file model, kept for reference
|
|-- pyproject.toml         uv project; points PyTorch at the CUDA index
`-- requirements.txt       the same dependencies, for pip
```

---

## 11. Configuration

All settings are in `config.py`. Change them there and every other file follows.

| Setting | Default | Meaning |
|---|---|---|
| `EMBEDDING_DIM` | 256 | model dimension `D` |
| `NUM_HEADS` | 4 | attention heads (`EMBEDDING_DIM` must be divisible by it) |
| `NUM_ENCODER_LAYERS` | 3 | encoder layers |
| `NUM_DECODER_LAYERS` | 3 | decoder layers |
| `DROPOUT` | 0.1 | dropout rate |
| `MAX_LENGTH` | 128 | longest question or answer, in tokens |
| `BATCH_SIZE` | 16 | pairs per training step |
| `EPOCHS` | 250 | passes over the training data |
| `LEARNING_RATE` | 0.0003 | AdamW learning rate |
| `VALIDATION_SPLIT` | 0.1 | share of pairs held out for validation |
| `MAX_ANSWER_TOKENS` | 100 | longest generated answer |
| `DEVICE` | GPU if available | set automatically |

After changing the model size, the data or the vocabulary, run `train.py` again before chatting.

---

## 12. Engineering notes

Problems found during development and how they were fixed:

| Problem | Cause | Fix |
|---|---|---|
| Training ran on the CPU | uv installed the CPU-only PyTorch build on Windows | `pyproject.toml` points PyTorch at the CUDA 13.2 index |
| Crash: "value cannot be converted to type c10::Half" | the `-1e9` mask value overflows 16-bit floats | mask with `torch.finfo(dtype).min` |
| Training loss became NaN late in training | float16 activations overflowed | bfloat16 mixed precision; non-finite batches are skipped |
| Poor chat answers after training | the best-validation checkpoint (epoch 10) was undertrained | chat uses the final model; the best-validation model is kept for reporting |
| Fluent but invented answers | a generative model always produces output | the safety layer refuses questions outside the training data |
| Validation questions were answered | the matcher included questions the model never trained on | the matcher uses training questions only |
| "summary:" at the start of answers | some MedQuAD answers begin with "Summary :" | removed in `prepare_data.py` |

---

## 13. Limitations

- **Memorisation, not understanding.** The model reproduces its 3,600 training answers almost perfectly but scores F1 0.33 on unseen questions. It cannot reason about conditions it has not seen.
- **Narrow coverage.** MedQuAD focuses on rare and genetic conditions from NIH sites, so everyday questions ("I have a fever, what should I do?") are refused.
- **Shortened answers.** Answers are cut to 1-3 sentences, so details and caveats from the original NIH text are lost.
- **Word-level tokenizer.** Words not seen in training become `<UNK>`, and many rare disease names appear only once.
- **Template-based matching.** The safety layer relies on MedQuAD's question templates and on the condition being named fully enough. Unusual phrasings may be refused even when the answer is known.
- **Translation quality.** Rare medical terms may be mistranslated by NLLB-200, which can stop the safety layer from finding a match.
- **Not medical advice.** The system gives general reference text, not personalised advice.

---

## 14. Future work

- Subword tokenization (byte-pair encoding) to handle rare medical words.
- More data and several wordings per question, to improve generalisation.
- A comparison with a pre-trained encoder-decoder model fine-tuned on the same 3,600 pairs and tested on the same 400 unseen questions, to measure the effect of pre-training.
- Retrieval-augmented generation that cites the NIH source page for each answer.
- Evaluation with BLEU or ROUGE, and human evaluation by clinicians.

---

## 15. Credits and licences

- **Architecture:** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., and Polosukhin, I. (2017). *Attention Is All You Need.* Advances in Neural Information Processing Systems 30.
- **Dataset:** Ben Abacha, A. and Demner-Fushman, D. (2019). *A Question-Entailment Approach to Question Answering.* BMC Bioinformatics 20, 511. Dataset at https://github.com/abachaa/MedQuAD, licensed CC BY 4.0. The answers in `data/qa.json` are shortened from the originals.
- **Translation model:** NLLB Team et al. (2022). *No Language Left Behind: Scaling Human-Centered Machine Translation.* `facebook/nllb-200-distilled-600M`, licensed CC BY-NC 4.0 (non-commercial use only).
- **Language identification model:** `qanastek/51-languages-classifier`, licensed CC BY 4.0.
- **Frameworks:** PyTorch, Hugging Face Transformers, Gradio.

Developed by **Poorna Chandra S** as an M.Tech project at RV University.