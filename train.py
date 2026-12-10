# =====================================================================
# train.py  -  TRAINS THE TRANSFORMER (uses your GPU if PyTorch can see it)
# =====================================================================
# Run:  uv run train.py      (or: python train.py)
#
# Steps:
#   1. Check the device (GPU or CPU) and print it
#   2. Load the Q&A pairs
#   3. Build + save the tokenizer (vocabulary)
#   4. Split the data into training (90%) and validation (10%)
#   5. Train for EPOCHS rounds, saving the best model
#
# GPU speed-ups used here (only when a GPU is found):
#   - Mixed precision (AMP): most maths runs in 16-bit floats, which is
#     about 2x faster on RTX cards and uses less GPU memory.
#     We use bfloat16 when the GPU supports it (RTX 30xx and newer):
#     it has the same range as normal 32-bit floats, so numbers can't
#     overflow to inf/NaN. Older GPUs fall back to float16 + GradScaler.
#   - pin_memory + non_blocking: copies batches to the GPU faster.
#
# WHICH MODEL IS SAVED?
#   saved_model/model.pth          -> the model after the LAST epoch.
#                                     chat.py uses this one.
#   saved_model/best_val_model.pth -> the epoch with the lowest validation loss.
#   Why not use the best-validation model for chatting? The validation
#   questions are about diseases the model never saw, so validation loss
#   stops improving early. A chatbot that answers from its data has to
#   LEARN the training answers, which needs all the epochs.
# =====================================================================

import os
import sys
import time
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, Subset

import config
from tokenizer import Tokenizer
from dataset import QADataset, collate_fn, load_qa_pairs, split_indices
from transformer import MedicalTransformer

USE_GPU = config.DEVICE.type == "cuda"

# bfloat16 if the GPU supports it (no overflow), otherwise float16
if USE_GPU and torch.cuda.is_bf16_supported():
    AMP_DTYPE = torch.bfloat16
else:
    AMP_DTYPE = torch.float16


def check_device():
    """Print which device is used. If it's the CPU, explain how to get the GPU."""
    if USE_GPU:
        name = torch.cuda.get_device_name(0)
        memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Training device: GPU  ->  {name} ({memory:.1f} GB)")
        print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}, "
              f"mixed precision: {str(AMP_DTYPE).replace('torch.', '')}")
        return

    print("Training device: CPU")
    print("\n" + "!" * 68)
    print("  PyTorch cannot see a GPU, so training will be VERY slow.")
    if torch.version.cuda is None:
        print("  Reason: you have the CPU-only build of PyTorch "
              f"({torch.__version__}).")
        print("  Fix (with uv): keep the [tool.uv.sources] lines in pyproject.toml,")
        print("                 then run:  uv sync --reinstall-package torch")
    else:
        print(f"  PyTorch has CUDA {torch.version.cuda}, but no GPU was found.")
        print("  Fix: update your NVIDIA driver, then check with `nvidia-smi`.")
    print("  Then check with:  uv run check_gpu.py")
    print("!" * 68)
    answer = input("\nContinue training on the CPU anyway? [y/N] ").strip().lower()
    if answer != "y":
        sys.exit(0)


def run_one_batch(model, source, target, criterion):
    """
    TEACHER FORCING - the decoder is given the correct answer, shifted by
    one, and must predict the next word at every position:

        target          : <BOS> asthma is a lung disease . <EOS>
        decoder_input   : <BOS> asthma is a lung disease .          (drop last)
        expected_output :       asthma is a lung disease . <EOS>    (drop first)

    Returns the loss (how wrong the predictions were).
    """
    # non_blocking=True: the copy to the GPU can overlap with other work
    source = source.to(config.DEVICE, non_blocking=True)
    target = target.to(config.DEVICE, non_blocking=True)

    decoder_input = target[:, :-1]
    expected_output = target[:, 1:]

    # autocast = mixed precision. On the GPU, matrix maths runs in 16-bit
    # (faster); PyTorch keeps sensitive parts like softmax in 32-bit.
    # On the CPU, enabled=False so nothing changes.
    with torch.autocast(device_type="cuda", dtype=AMP_DTYPE, enabled=USE_GPU):
        logits = model(source, decoder_input)       # (batch, length, vocab_size)

        # CrossEntropyLoss wants a flat list of predictions and correct answers:
        #   logits  -> (batch * length, vocab_size)
        #   targets -> (batch * length)
        return criterion(
            logits.reshape(-1, logits.shape[-1]).float(),
            expected_output.reshape(-1),
        )


def main():
    # ---------------- 1. Device ----------------
    check_device()
    if USE_GPU:
        torch.backends.cudnn.benchmark = True   # let cuDNN pick the fastest kernels

    # ---------------- 2. Load data ----------------
    qa_pairs = load_qa_pairs(config.DATA_PATH)
    print("Q&A pairs:", len(qa_pairs))

    # ---------------- 3. Tokenizer ----------------
    tokenizer = Tokenizer()
    all_texts = [p["question"] for p in qa_pairs] + [p["answer"] for p in qa_pairs]
    tokenizer.build_vocab(all_texts)
    print("Vocabulary size:", tokenizer.vocab_size)

    os.makedirs("saved_model", exist_ok=True)
    tokenizer.save(config.TOKENIZER_PATH)

    # ---------------- 4. Train / validation split ----------------
    dataset = QADataset(qa_pairs, tokenizer)

    # Fixed seed -> the same split every run. chat.py uses the same split,
    # so it only answers questions the model actually trained on.
    train_idx, val_idx = split_indices(len(dataset))
    train_data, val_data = Subset(dataset, train_idx), Subset(dataset, val_idx)
    print(f"Training on {len(train_data)} pairs, validating on {len(val_data)}")

    # pin_memory=True keeps batches in "page-locked" memory -> faster GPU copies
    train_loader = DataLoader(train_data, batch_size=config.BATCH_SIZE, shuffle=True,
                              collate_fn=collate_fn, pin_memory=USE_GPU)
    val_loader = DataLoader(val_data, batch_size=config.BATCH_SIZE, shuffle=False,
                            collate_fn=collate_fn, pin_memory=USE_GPU)

    # ---------------- 5. Model, loss, optimizer ----------------
    # Store the settings in a dict so they are saved WITH the weights.
    # chat.py reads them back, so the two files can never disagree.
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

    # ignore_index=PAD_ID -> padding positions don't count toward the loss
    criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_ID)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)

    # GradScaler: float16 can round tiny gradients down to zero.
    # The scaler multiplies the loss up before backward() and divides the
    # gradients back down before the update. Only needed for float16
    # (bfloat16 has enough range), so it's switched off otherwise.
    scaler = torch.amp.GradScaler("cuda", enabled=USE_GPU and AMP_DTYPE == torch.float16)

    # ---------------- 6. Training loop ----------------
    best_val_loss = float("inf")
    print()

    for epoch in range(1, config.EPOCHS + 1):
        start = time.time()

        # ----- TRAIN -----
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

        # ----- VALIDATE (no learning, just measuring) -----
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

        # ----- SAVE the latest model every epoch (chat.py uses this) -----
        torch.save(checkpoint, config.MODEL_PATH)

        # ----- ALSO keep the best-validation model, for your report -----
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(checkpoint, config.BEST_VAL_MODEL_PATH)
            message += "  <- best val"

        print(message)

    print(f"\nTraining finished. Final train loss {train_loss:.4f}, "
          f"best validation loss {best_val_loss:.4f}")
    print(f"Chat model saved to {config.MODEL_PATH}")
    print("Now run:  uv run evaluate.py   and   uv run chat.py")


# Only run main() when this file is run directly (python train.py),
# not when it's imported. Also required on Windows for DataLoader.
if __name__ == "__main__":
    main()
