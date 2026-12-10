# =====================================================================
# test_model.py  -  WALK THROUGH THE TRANSFORMER, STEP BY STEP
# =====================================================================
# Run:  python test_model.py        (no training needed)
#
# Runs one tiny fake batch through each file in transformer/, in the
# same order as the steps, and prints the shape after every step.
# Then it checks that the masks really work.
# =====================================================================

import torch

from transformer.embeddings import TransformerEmbedding
from transformer.attention import MultiHeadAttention
from transformer.feed_forward import FeedForward
from transformer.masks import make_source_mask, make_target_mask
from transformer.encoder import Encoder
from transformer.decoder import Decoder
from transformer import MedicalTransformer

torch.manual_seed(0)
VOCAB, D, H, MAXLEN = 50, 128, 4, 128

# A fake batch: 2 questions (length 6) and 2 answers (length 5)
# 2 = <BOS>, 3 = <EOS>, 0 = <PAD>
source = torch.tensor([[2, 10, 11, 12, 13, 3],
                       [2, 20, 21, 3, 0, 0]])
target = torch.tensor([[2, 30, 31, 32, 33],
                       [2, 40, 41, 0, 0]])


def show(step, name, tensor, meaning):
    print(f"{step:<8} {name:<26} {str(tuple(tensor.shape)):<16} {meaning}")


print("\nB = batch, L = length, D = 128, H = 4 heads, d = 32 per head\n")
print(f"{'STEP':<8} {'WHAT':<26} {'SHAPE':<16} MEANING")
print("-" * 78)
show("input", "question ids", source, "(B, Ls)")
show("input", "answer ids", target, "(B, Lt)")

# STEP 1 - embeddings
emb = TransformerEmbedding(VOCAB, D, MAXLEN, dropout=0.0)
x_src = emb(source)
x_tgt = emb(target)
show("1", "embedded question", x_src, "(B, Ls, D) one vector per word")

# STEP 2 - attention
mha = MultiHeadAttention(D, H, dropout=0.0)
show("2", "split into heads", mha.split_heads(x_src), "(B, H, Ls, d)")
out = mha(x_src, x_src)
show("2", "attention weights", mha.attention_weights, "(B, H, Lq, Lk) who looks at whom")
show("2", "attention output", out, "(B, Ls, D) same shape as input")

# STEP 3 - feed-forward
ff = FeedForward(D, dropout=0.0)
show("3", "feed-forward output", ff(out), "(B, Ls, D)")

# STEP 4 - masks
src_mask = make_source_mask(source)
tgt_mask = make_target_mask(target)
show("4", "source mask", src_mask, "(B, 1, 1, Ls) blocks <PAD>")
show("4", "target mask", tgt_mask, "(B, 1, Lt, Lt) blocks <PAD> + future")

# STEP 5 - encoder
encoder = Encoder(3, D, H, dropout=0.0)
memory = encoder(x_src, src_mask)
show("5", "encoder memory", memory, "(B, Ls, D) understood question")

# STEP 6 - decoder
decoder = Decoder(3, D, H, dropout=0.0)
dec_out = decoder(x_tgt, memory, tgt_mask, src_mask)
show("6", "decoder output", dec_out, "(B, Lt, D)")

# STEP 7 - full model
model = MedicalTransformer(VOCAB, D, H, 3, 3, MAXLEN)
model.eval()
logits = model(source, target)
show("7", "final scores", logits, "(B, Lt, vocab) score per word")

print("-" * 78)
print(f"Trainable parameters in the full model: "
      f"{sum(p.numel() for p in model.parameters()):,}")

print("\nTarget mask for answer 2  [2, 40, 41, PAD, PAD]   (1 = blocked):")
print(tgt_mask[1, 0].int())

# ---------------------------------------------------------------- checks
print("\nCHECK 1 - causal mask")
changed = target.clone()
changed[0, 4] = 45                                   # change the LAST word
same_past = torch.allclose(logits[0, :4], model(source, changed)[0, :4], atol=1e-5)
print("  Changed word 5. Predictions for words 1-4 unchanged?",
      "YES - no peeking!" if same_past else "NO - bug!")

print("CHECK 2 - padding mask")
t = torch.tensor([[2, 40, 41]])
same_pad = torch.allclose(model(torch.tensor([[2, 20, 21, 3]]), t),
                          model(torch.tensor([[2, 20, 21, 3, 0, 0, 0]]), t), atol=1e-5)
print("  Added 3 <PAD> to the question. Output unchanged?",
      "YES - padding ignored!" if same_pad else "NO - bug!")

print("CHECK 3 - attention weights are percentages")
w = model.encoder.layers[0].self_attention.attention_weights
rows_ok = torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
print("  Every row of attention weights sums to 1?", "YES" if rows_ok else "NO - bug!")

assert same_past and same_pad and rows_ok
print("\nAll checks passed.")
