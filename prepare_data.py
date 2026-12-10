# =====================================================================
# prepare_data.py  -  BUILD data/qa.json FROM THE MedQuAD DATASET
# =====================================================================
# You only need this if you want to rebuild or resize the dataset.
# data/qa.json (4,000 pairs) is already included.
#
#   git clone https://github.com/abachaa/MedQuAD.git
#   python prepare_data.py                 # 4,000 pairs (default)
#   python prepare_data.py --samples 8000  # more pairs
#
# MedQuAD (Ben Abacha & Demner-Fushman, 2019) contains medical
# question-answer pairs written by US National Institutes of Health
# websites (NIH, NCI, NIDDK, NINDS, NHLBI, CDC, GARD, Genetics Home
# Reference...). License: CC BY 4.0.
#
# What this script does:
#   1. Reads every <QAPair> from the XML files in collections 1-9
#      (collections 10-12 have their answers removed for copyright reasons)
#   2. Cleans each answer and keeps only its first 1-3 sentences
#      (max ~55 words). A small model can't learn to write 300-word answers.
#   3. Throws away answers that are link lists, symptom tables or
#      clinical-trial boilerplate
#   4. Removes duplicate questions, shuffles, keeps N pairs
# =====================================================================

import argparse
import glob
import html
import json
import random
import re
import xml.etree.ElementTree as ET

# Answers containing any of these are mostly lists/links, not real answers
BAD_PHRASES = [
    "These resources address", "Human Phenotype Ontology", "Genetic Testing Registry",
    "This section", "ClinicalTrials.gov", "Approximate number of patients",
    "Signs and Symptoms", "You can find", "Click here", "See a list",
    "Related Information", "Researchers are", "clinical trials", "Clinical trials",
    "Orphanet", "Medical Encyclopedia", "http", "www.", "GeneReviews", "the following",
]


def read_medquad(folder):
    """Yield (question, raw_answer, question_type, source) from the XML files."""
    for path in sorted(glob.glob(f"{folder}/[1-9]_*/*.xml")):
        try:
            root = ET.parse(path).getroot()
        except ET.ParseError:
            continue
        for qa in root.iter("QAPair"):
            q, a = qa.find("Question"), qa.find("Answer")
            if q is None or a is None or not (a.text or "").strip():
                continue
            yield " ".join(q.text.split()), a.text, q.get("qtype"), root.get("source")


def short_answer(raw):
    """Clean an answer and keep its first 1-3 sentences, or return None to skip it."""
    text = " ".join(html.unescape(raw).split())
    text = re.sub(r"^(Key Points|Summary)\s*:?\s*", "", text)
    # Many answers start by repeating the question: "What causes X? X is caused by..."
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--medquad", default="MedQuAD", help="path to the cloned MedQuAD repo")
    ap.add_argument("--samples", type=int, default=4000)
    ap.add_argument("--out", default="data/qa.json")
    args = ap.parse_args()

    seen, pairs = set(), []
    for question, raw, qtype, source in read_medquad(args.medquad):
        # Tidy the ending: "Who is at risk for Shingles? ?" -> "...Shingles?"
        question = re.sub(r"[\s?]+$", "", question) + "?"
        if qtype in ("research", "support groups"):        # mostly boilerplate
            continue
        if question.lower() in seen or len(question.split()) > 25:
            continue
        # Some titles make odd questions, e.g.
        # "What causes What I need to know about ...?"  -> skip them
        if "what i need to know" in question.lower() or "??" in question:
            continue
        if re.search(r"\bfor\?$", question):           # "Who is at risk for?" (no condition)
            continue
        answer = short_answer(raw)
        if answer is None:
            continue
        seen.add(question.lower())
        pairs.append({"question": question, "answer": answer,
                      "qtype": qtype, "source": source})

    print("usable pairs:", len(pairs))
    random.seed(42)                      # same 4,000 pairs every time
    random.shuffle(pairs)
    pairs = pairs[: args.samples]

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(pairs, f, indent=1, ensure_ascii=False)
    print(f"saved {len(pairs)} pairs to {args.out}")


if __name__ == "__main__":
    main()
