# =====================================================================
# evaluate.py  -  HOW GOOD IS THE TRAINED CHATBOT?
# =====================================================================
# Run:  uv run evaluate.py                    (50 questions per group, quick)
#       uv run evaluate.py --n 400 --save results.json   (fuller report)
#
# 1. MODEL: asks the Transformer questions and compares its answers with
#    the real answers from the data:
#      - TRAIN questions      : seen during training (tests learning)
#      - VALIDATION questions : never seen (tests generalisation)
#    Score = word-overlap F1 between the bot's answer and the real one:
#      1.00 = the same words, 0.00 = nothing in common.
#    "Exact" = F1 above 0.95 (same answer, maybe tiny differences).
#
# 2. SAFETY CHECK: how often the matcher sends a known question to its
#    own answer, and how it handles everyday questions.
# =====================================================================

import argparse
import json
import random
import re
import time
from collections import defaultdict

import config
from chat import load_chatbot, generate_answer, build_matcher, reply
from dataset import load_qa_pairs, split_indices


def words(text):
    return re.findall(r"\w+", text.lower())


def f1(prediction, truth):
    p, t = words(prediction), words(truth)
    common = sum(min(p.count(w), t.count(w)) for w in set(p))
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(t)
    return 2 * precision * recall / (precision + recall)


def score_group(name, indices, pairs, tokenizer, model, n, show=3):
    random.seed(0)
    sample = random.sample(indices, min(n, len(indices)))
    rows, by_type = [], defaultdict(list)
    start = time.time()
    for i in sample:
        answer = generate_answer(pairs[i]["question"], tokenizer, model)
        s = f1(answer, pairs[i]["answer"])
        rows.append({"question": pairs[i]["question"], "qtype": pairs[i].get("qtype"),
                     "bot": answer, "real": pairs[i]["answer"], "f1": round(s, 4)})
        by_type[pairs[i].get("qtype")].append(s)

    scores = [r["f1"] for r in rows]
    avg = sum(scores) / len(scores)
    exact = sum(s > 0.95 for s in scores)
    print(f"\n{name}: {len(scores)} questions | average F1 {avg:.2f} | "
          f"{exact}/{len(scores)} exact ({100 * exact / len(scores):.0f}%) | "
          f"{(time.time() - start) / len(scores) * 1000:.0f} ms per answer")
    for r in rows[:show]:
        print("  Q:   ", r["question"])
        print("  Bot: ", r["bot"])
        print("  Real:", r["real"][:150])

    return {"n": len(scores), "avg_f1": avg, "exact": exact,
            "by_type": {t: {"n": len(v), "avg_f1": sum(v) / len(v)}
                        for t, v in sorted(by_type.items(), key=lambda x: -len(x[1]))},
            "f1_scores": scores, "examples": rows[:10]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="questions per group")
    ap.add_argument("--save", default=None, help="save all results to this JSON file")
    args = ap.parse_args()

    tokenizer, model = load_chatbot()
    pairs = load_qa_pairs(config.DATA_PATH)
    train_idx, val_idx = split_indices(len(pairs))     # same split as train.py

    results = {
        "train": score_group("TRAIN (seen)", train_idx, pairs, tokenizer, model, args.n),
        "validation": score_group("VALIDATION (unseen)", val_idx, pairs, tokenizer, model, args.n),
    }

    # ---- Safety check ----
    matcher = build_matcher()
    train_pairs = [pairs[i] for i in train_idx]
    self_ok = sum((matcher.match(p["question"])[0] or {}).get("answer") == p["answer"]
                  for p in train_pairs)
    val_refused = sum(matcher.match(pairs[i]["question"])[0] is None for i in val_idx)
    print(f"\nSAFETY CHECK: {self_ok}/{len(train_pairs)} training questions go to their own answer; "
          f"{val_refused}/{len(val_idx)} unseen validation questions are refused or redirected")
    results["matcher"] = {"train_self_match": self_ok, "train_total": len(train_pairs),
                          "val_refused": val_refused, "val_total": len(val_idx)}

    print("\nEVERYDAY QUESTIONS (full chatbot, with the safety check):")
    everyday = []
    for q in ["What is cancer?", "I have fever what to do", "Is neurofibromatosis type 1 inherited?",
              "my stomach hurts", "can I eat mango", "chest pain"]:
        r = reply(q, tokenizer, model, matcher)
        everyday.append({"question": q, "reply": r})
        print(f"\n  You: {q}")
        print("  Bot:", r.replace("\n", "\n       "))
    results["everyday"] = everyday

    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, ensure_ascii=False)
        print(f"\nSaved results to {args.save}")


if __name__ == "__main__":
    main()
