# =====================================================================
# chat.py  -  TALK TO THE TRAINED CHATBOT
# =====================================================================
# Run:  python chat.py     (after python train.py)
#
# In training the decoder was GIVEN the correct answer (teacher forcing).
# Now there is no answer, so the decoder builds it ONE WORD AT A TIME:
#
#   decoder sees: <BOS>                    -> predicts "asthma"
#   decoder sees: <BOS> asthma             -> predicts "is"
#   decoder sees: <BOS> asthma is          -> predicts "a"
#   ...                                    -> predicts <EOS>  -> stop
#
# This is called AUTOREGRESSIVE GREEDY DECODING
# ("greedy" = always pick the single highest-scoring word).
#
# SAFETY: before the Transformer answers, matcher.py checks that the
# question is about a condition in the training data. If it isn't, the
# bot says so instead of making up an answer.
# =====================================================================

import re

import torch

import config
from tokenizer import Tokenizer
from dataset import text_to_ids, load_qa_pairs, split_indices
from transformer import MedicalTransformer
from matcher import QuestionMatcher


def load_chatbot():
    """Load the saved vocabulary and model weights."""
    tokenizer = Tokenizer()
    tokenizer.load(config.TOKENIZER_PATH)

    checkpoint = torch.load(config.MODEL_PATH, map_location=config.DEVICE,
                            weights_only=True)

    # Rebuild the model with the SAME settings used in training,
    # then pour the trained weights into it.
    model = MedicalTransformer(**checkpoint["settings"]).to(config.DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()   # dropout OFF

    return tokenizer, model


@torch.no_grad()   # no training here, so no gradients needed
def generate_answer(question, tokenizer, model):

    # 1. Question -> ids. text_to_ids also cuts very long questions,
    #    which would otherwise crash the position embedding.
    source_ids = text_to_ids(tokenizer, question)
    source = torch.tensor([source_ids], device=config.DEVICE)   # shape (1, len)

    # 2. Run the ENCODER only ONCE. The question doesn't change while
    #    we write the answer, so its "memory" can be reused every step.
    memory, source_mask = model.encode(source)

    # 3. The answer starts with only <BOS>.
    answer_ids = [config.BOS_ID]

    # Never longer than MAX_LENGTH (position embedding limit)
    max_steps = min(config.MAX_ANSWER_TOKENS, config.MAX_LENGTH - 1)

    for _ in range(max_steps):
        target = torch.tensor([answer_ids], device=config.DEVICE)

        # Only the DECODER runs each step (it reads the encoder's memory
        # through cross-attention).
        logits = model.decode(target, memory, source_mask)   # (1, current_len, vocab_size)

        # Only the LAST position matters: it's the guess for the next word.
        next_id = logits[0, -1].argmax().item()

        if next_id == config.EOS_ID:          # model says "I'm done"
            break
        answer_ids.append(next_id)

    # 4. ids -> text (skip the starting <BOS>)
    return tokenizer.decode(answer_ids[1:])


# A small model trained on 4,000 short answers can sound confident and
# still be wrong. Always show this, and never use the bot for real
# medical decisions.
DISCLAIMER = ("NOTE: This is a student learning project, not a doctor. Answers can be\n"
              "wrong or incomplete. For medical advice, see a qualified health professional.")

# Words that suggest an emergency -> always show where to get urgent help
EMERGENCY_WORDS = ["chest pain", "can't breathe", "cannot breathe", "not breathing",
                   "unconscious", "fainted", "seizure", "heavy bleeding", "severe bleeding",
                   "stroke", "heart attack", "overdose", "poison", "suicide",
                   "kill myself", "end my life", "self harm", "hurt myself"]
EMERGENCY_NOTE = ("If this is an emergency, call your local emergency number now "
                  "(India: 112, ambulance 108).\n"
                  "If you're thinking about harming yourself, you can call Tele-MANAS "
                  "on 14416 (India, free, 24x7).")


def same_question(a, b):
    """True if two questions have the same words (ignoring case and punctuation)."""
    def norm(t):
        return " ".join(re.findall(r"[a-z0-9]+", t.lower()))
    return norm(a) == norm(b)


def reply(question, tokenizer, model, matcher):
    """Decide how to answer, and return the text to print."""
    lines = []
    if any(w in question.lower() for w in EMERGENCY_WORDS):
        lines.append(EMERGENCY_NOTE + "\n")

    pair, suggestions = matcher.match(question)

    if pair is None:
        # Not in the training data -> say so, don't guess
        lines.append("Sorry, I don't have reliable information about that in my data,\n"
                     "so I won't guess. Please ask a doctor or another qualified health professional.")
        if suggestions:
            lines.append("\nQuestions I can answer that might be related:")
            lines += [f"  - {q}" for q in suggestions]
        return "\n".join(lines)

    # The Transformer answers the KNOWN question, exactly as it was trained.
    if not same_question(question, pair["question"]):
        lines.append(f"(Answering: {pair['question']})")
    lines.append(generate_answer(pair["question"], tokenizer, model))
    return "\n".join(lines)


def build_matcher():
    """
    A matcher over the TRAINING questions only. The 10% validation questions
    were never learned by the model, so the bot must not claim to know them.
    """
    pairs = load_qa_pairs(config.DATA_PATH)
    train_idx, _ = split_indices(len(pairs))
    return QuestionMatcher([pairs[i] for i in train_idx])


def main():
    tokenizer, model = load_chatbot()
    matcher = build_matcher()

    print("\n=== MEDICAL INFORMATION CHATBOT ===")
    print(DISCLAIMER)
    print("Ask questions like: 'What is cancer?' or 'Is neurofibromatosis type 1 inherited?'")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nYou: ").strip()

        if question.lower() in ("exit", "quit"):
            break
        if not question:          # ignore empty Enter presses
            continue

        print("Chatbot:", reply(question, tokenizer, model, matcher))


if __name__ == "__main__":
    main()
