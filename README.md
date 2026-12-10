# Medical Information Chatbot

An **Encoder–Decoder Transformer built from scratch in PyTorch**, trained on
**4,000 medical question–answer pairs** from NIH's MedQuAD dataset.

No `nn.Transformer`: attention, masks, the encoder and the decoder are all written
by hand, one small file per idea, following *Attention Is All You Need* (2017).

> ⚠️ **This is a student learning project, not a medical tool.** A small model
> trained on 4,000 short answers can produce confident, fluent and **wrong**
> answers, especially for questions it never saw in training. Never use it for
> real health decisions. Always consult a qualified health professional.

---

## Quick start (with uv, using your NVIDIA GPU)

```bash
uv sync --reinstall-package torch   # installs the CUDA (GPU) build of PyTorch
uv run check_gpu.py                 # must say: CUDA available : True
uv run test_model.py                # walk through the model step by step
uv run train.py                     # train  (prints "Training device: GPU -> ...")
uv run evaluate.py                  # how well did it learn?  (--n 400 --save results.json for more)
uv run chat.py                      # chat   (type 'exit' to quit)
```

```text
You: is neurofibromatosis type 1 inherited
Chatbot: (Answering: Is Neurofibromatosis type 1 inherited?)
neurofibromatosis type 1 ( nf1 ) is inherited in an autosomal dominant manner. ...

You: i have fever what to do
Chatbot: Sorry, I don't have reliable information about that in my data,
so I won't guess. Please ask a doctor or another qualified health professional.

Questions I can answer that might be related:
  - What are the symptoms of Typhoid Fever?
  - What is (are) Rheumatic Fever?
```

## Multilingual web demo

```bash
uv run app.py        # opens http://127.0.0.1:7860
```

Ask in Hindi, Kannada, Tamil, Telugu, English or many other languages. Two
pre-trained Hugging Face models wrap our own Transformer:

```text
your language ─► detect language ─► translate to English ─► OUR TRANSFORMER
                 (51-languages-       (NLLB-200)               (+ safety check)
                  classifier)                                        │
your language ◄──────────── translate back (NLLB-200) ◄── English answer
```

- `translator.py` uses `qanastek/51-languages-classifier` (CC BY 4.0) to detect the
  language and `facebook/nllb-200-distilled-600M` (CC BY-NC 4.0, non-commercial use)
  to translate. You can also pick the language from the dropdown, which adds
  languages the detector doesn't know, such as Marathi, Gujarati and Punjabi.
- The first run downloads about 3.5 GB of models; after that they load from the cache.
- The page shows every step (language, English question, matched question,
  English answer, translated answer), so you can explain the pipeline in a demo.
- Only translation and detection are pre-trained. The medical answers still come
  from our Transformer built from scratch.

## How the chatbot answers safely

A small Transformer will always produce *something*, even about topics it never
learned, and it can sound confident while being wrong. So `chat.py` works in two steps:

1. **`matcher.py` checks the question against the 3,600 training questions**
   (the 400 validation questions were never learned, so they're excluded). It answers
   only if the user named the whole condition ("rheumatic fever", not just "fever")
   and asked the same kind of question (symptoms, treatment, causes, inheritance and
   so on). Otherwise the bot says it doesn't know and suggests related questions it
   can answer.
2. **The Transformer then generates the answer** to the matched known question, and
   the bot shows which question it answered.

If a message mentions an emergency ("chest pain", "can't breathe", "suicide" and
so on), the bot first shows emergency numbers (India: 112, ambulance 108,
Tele-MANAS 14416).

**Using pip instead of uv?** `pip install -r requirements.txt` also installs the GPU
build, because `requirements.txt` points pip at the CUDA index.

### Why the GPU needs special setup

On Windows, `uv` installs the **CPU-only** PyTorch from PyPI by default. Then
`train.py` prints `Training device: CPU` and training is very slow.
`pyproject.toml` fixes this by telling uv to download PyTorch from NVIDIA's CUDA index:

```toml
[tool.uv.sources]
torch = [{ index = "pytorch-cuda" }]

[[tool.uv.index]]
name = "pytorch-cuda"
url = "https://download.pytorch.org/whl/cu132"   # CUDA 13.2; use cu126 for older drivers
explicit = true
```

If `check_gpu.py` still says `False`, run `nvidia-smi`. If that fails, install the
latest NVIDIA driver.

On the GPU, `train.py` also uses **mixed precision** (16-bit maths, about 2× faster
on RTX cards) and pinned memory for faster data copies. It uses **bfloat16** where the
GPU supports it (RTX 30xx and newer). bfloat16 has the same range as 32-bit numbers,
so values can't overflow to `nan` the way they can with float16.

---

## Project structure

```text
├── pyproject.toml           uv project + GPU (CUDA) PyTorch source
├── config.py                1  all settings in one place
├── tokenizer.py             2  text ⇄ numbers
├── dataset.py               3  Q&A pairs → padded batches
│
├── transformer/             the model, built step by step
│   ├── embeddings.py        Step 1  token embedding + positional encoding
│   ├── attention.py         Step 2  scaled dot-product + multi-head attention
│   ├── feed_forward.py      Step 3  expand → ReLU → shrink, per word
│   ├── masks.py             Step 4  padding mask + causal mask
│   ├── encoder.py           Step 5  EncoderLayer ×3
│   ├── decoder.py           Step 6  DecoderLayer ×3 (with cross-attention)
│   ├── model.py             Step 7  MedicalTransformer: wires steps 1–6
│   └── __init__.py
│
├── train.py                 teacher forcing + training loop (GPU + mixed precision)
├── matcher.py               "do I know this?": matches questions to known conditions
├── chat.py                  matcher + greedy decoding, disclaimer, emergency notice
├── evaluate.py              scores the trained bot on seen and unseen questions
├── translator.py            Hugging Face language detection + NLLB-200 translation
├── app.py                   simple multilingual web demo (Gradio)
├── test_model.py            prints every shape, checks the masks
├── check_gpu.py             can PyTorch see your GPU?
├── prepare_data.py          rebuilds data/qa.json from MedQuAD
│
├── data/qa.json             4,000 medical Q&A pairs
└── saved_model/             created by train.py
    ├── model.pth            model after the last epoch (chat uses this)
    └── best_val_model.pth   epoch with the lowest validation loss
```

Read the files in the order of the numbers and steps above. Each file only uses the ones before it.

---

## The dataset

`data/qa.json` has 4,000 pairs taken from **MedQuAD**: questions and answers
written by US National Institutes of Health websites (NIH, NCI, NIDDK, NINDS,
NHLBI, CDC, GARD and Genetics Home Reference).

```json
{"question": "Is hypochondroplasia inherited?",
 "answer": "Hypochondroplasia is inherited in an autosomal dominant pattern, which means one copy of the altered gene in each cell is sufficient to cause the disorder.",
 "qtype": "inheritance", "source": "GHR"}
```

| | |
|---|---|
| Pairs | 4,000 (from 10,358 usable after cleaning) |
| Question types | what is it, symptoms, causes, inheritance, genetic changes, frequency, treatment, diagnosis, outlook, prevention |
| Answer length | first 1–3 sentences of the NIH answer, median 29 words, max 60 |
| Vocabulary | about 9,200 words |
| Fields used by the code | `question`, `answer` (`qtype` and `source` are just for reference) |

**To rebuild or resize it:**

```bash
git clone https://github.com/abachaa/MedQuAD.git
uv run prepare_data.py --samples 4000
```

The script keeps only collections 1–9 (10–12 have their answers removed for
copyright reasons). It shortens each answer and drops link lists, symptom tables
and clinical-trial boilerplate.

**Credit (required by the CC BY 4.0 licence):**
Asma Ben Abacha and Dina Demner-Fushman. *A Question-Entailment Approach to
Question Answering.* BMC Bioinformatics, 2019. Dataset: https://github.com/abachaa/MedQuAD.
Licensed under CC BY 4.0. The answers in `data/qa.json` are shortened from the originals.

---

## Model at a glance

| Setting | Value |
|---|---|
| Embedding size (`D`) | 256 |
| Attention heads | 4 (64 numbers each) |
| Encoder / decoder layers | 3 / 3 |
| Feed-forward size | 1,024 |
| Parameters | ≈ 10 million (most are in the 9,165-word embedding and output layers) |
| Loss / optimizer | cross-entropy (ignores `<PAD>`) / AdamW |

All of these settings are in `config.py`.

---

## Limitations (important for a medical bot)

- **It only knows the 4,000 questions in its data.** The matcher makes it refuse
  everything else, including everyday questions like "I have fever, what should I do?"
  that MedQuAD doesn't cover.
- **Why `model.pth` is the last epoch, not the best-validation one:** the validation
  questions are about *different* diseases, so validation loss stops improving after
  a few epochs while the model is still learning the training answers. A bot that
  answers from its data needs those answers learned, so chat uses the final model.
  Without the matcher, the model would fill in a familiar template for unknown
  conditions (e.g. "… is inherited in an autosomal recessive pattern"), which may be **false**.
- Answers are shortened to 1–3 sentences, so important details and caveats are cut.
- Word-level tokenizer: unseen words become `<UNK>`. Many rare disease names
  appear only once in the data.
- The data covers mostly rare and genetic conditions from NIH sites. It isn't a
  general medical knowledge base, and it can't give personal advice.
=======
# medical-multilingual-chatbot-transformer
>>>>>>> 9f6b8dcc708caa0e34776ab1e46a1c6429864f49
