# =====================================================================
# matcher.py  -  "DO I ACTUALLY KNOW ABOUT THIS?"
# =====================================================================
# A small Transformer trained on 4,000 answers will ALWAYS produce
# something, even for questions it knows nothing about. It can sound
# confident and be completely wrong. For a medical bot that's dangerous.
#
# So before the Transformer answers, chat.py asks this matcher to find
# the known question (from data/qa.json) that the user is asking about.
# A known question only counts as a match when:
#
#   1. CONDITION: the user named the whole condition.
#      "is rheumatic fever inherited"  -> matches "Rheumatic Fever"
#      "i have fever"                  -> does NOT ("fever" alone is not
#                                         "rheumatic fever")
#   2. TYPE: the user asked the same KIND of question
#      (symptoms, treatment, causes, inheritance, ...). Each pair in
#      qa.json has a "qtype" field telling us its kind.
#
# If there's no match, the bot says it doesn't know and suggests
# questions it CAN answer. It never makes up an answer.
#
# Rare words matter more than common ones: matching "acromegaly" is
# strong evidence, matching "disease" is weak. That's measured with
# IDF (inverse document frequency), as in search engines:
#   idf(word) = log(number of conditions / conditions containing the word)
# =====================================================================

import math
import re
from collections import Counter

# MedQuAD questions follow fixed templates, so the condition's name (X)
# can be cut out of each one exactly.
TEMPLATES = [
    r"what is \(are\) (.+)", r"what are the symptoms of (.+)",
    r"what are the treatments for (.+)", r"what causes (.+)", r"is (.+) inherited",
    r"how many people are affected by (.+)", r"what are the genetic changes related to (.+)",
    r"how to diagnose (.+)", r"how to prevent (.+)", r"what is the outlook for (.+)",
    r"who is at risk for (.+)", r"what to do for (.+)", r"do you have information about (.+)",
    r"what are the complications of (.+)", r"what are the stages of (.+)",
]

# Question types: the user's question is checked against these patterns
# in order, and the first match wins. Names = "qtype" values in qa.json.
QUESTION_TYPES = [
    ("symptoms",        r"symptom|signs?\b"),
    ("treatment",       r"treat|cure|therap|medicine|medication"),
    ("genetic changes", r"genetic change|\bgenes?\b|mutation"),
    ("inheritance",     r"inherit|hereditary|passed down|run in (the )?famil"),
    ("causes",          r"\bcause|why do|reason for"),
    ("frequency",       r"how many|how common|prevalen|affected by"),
    ("exams and tests", r"diagnos|\btests?\b|detect"),
    ("prevention",      r"prevent|avoid"),
    ("outlook",         r"outlook|prognosis|life expectancy|surviv"),
    ("susceptibility",  r"at risk|risk factor|who gets"),
    ("complications",   r"complication"),
    ("stages",          r"\bstages?\b"),
    ("considerations",  r"what to do|what should i do|self.?care|diet|lifestyle"),
    ("information",     r"what is|what are|what's|tell me about|information|define|meaning|explain"),
]

# Small words that are never part of a condition's identity
STOPWORDS = set("a an and the of in on for to with by or is are what how".split())

# Words people type that never name a condition ("can I eat ...", "my child has ...")
FILLER = STOPWORDS | set("""
i im me my mine you your we our it its this that these those can could do does did
have has had having should would will am was were be been get got please tell know
about any some much many very really also just feel feeling suffering from
""".split())

# Common short names -> the name used in the data
ALIASES = {
    "uti": "urinary tract infection", "utis": "urinary tract infections",
    "copd": "chronic obstructive pulmonary disease", "flu": "influenza",
    "bp": "blood pressure", "ibs": "irritable bowel syndrome",
    "ms": "multiple sclerosis", "als": "amyotrophic lateral sclerosis",
}

ANSWER_THRESHOLD = 0.8    # share of the condition's (IDF-weighted) words the user must mention
SUGGEST_THRESHOLD = 0.3   # below this, a condition isn't even worth suggesting


SAME_WORD = {"children": "child", "kids": "child", "kid": "child"}


def words(text):
    """Lowercase words, with plurals made singular ("infections" -> "infection")."""
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        w = SAME_WORD.get(w, w)
        if len(w) > 4 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
            w = w[:-1]
        out.append(w)
    return out


def condition_of(question):
    """'What are the symptoms of McCune-Albright syndrome?' -> 'albright mccune syndrome'"""
    q = question.strip().rstrip("?").strip()
    for t in TEMPLATES:
        m = re.fullmatch(t, q, flags=re.IGNORECASE)
        if m:
            q = m.group(1)
            break
    # Same words = same condition, in any order:
    # "McCune Albright" == "McCune-Albright", "Type 1 diabetes" == "Diabetes type 1"
    return " ".join(sorted({w for w in words(q) if w not in FILLER}))


def question_type(text):
    """What kind of question is this? Returns a qtype name, or None."""
    t = text.lower()
    for name, pattern in QUESTION_TYPES:
        if re.search(pattern, t):
            return name
    return None


class QuestionMatcher:

    def __init__(self, qa_pairs):
        # Group the known questions by condition:
        #   "kabuki syndrome" -> {"frequency": pair, "inheritance": pair, ...}
        self.conditions = {}
        for p in qa_pairs:
            name = condition_of(p["question"])
            if words(name):
                self.conditions.setdefault(name, {})[p.get("qtype")] = p

        self.names = {name: {w for w in words(name) if w not in STOPWORDS}
                      for name in self.conditions}
        df = Counter(w for ws in self.names.values() for w in ws)
        n = len(self.names)
        self.idf = {w: math.log((1 + n) / (1 + c)) + 1 for w, c in df.items()}
        # A word in more than 1% of condition names ("syndrome", "type", "1",
        # "disease") is too common to identify a condition on its own.
        self.common_idf = math.log((1 + n) / (1 + 0.01 * n)) + 1

    def _weight(self, ws):
        return sum(self.idf.get(w, 1.0) for w in ws)

    def match(self, text):
        """
        Returns (pair or None, suggestions)
          pair        : the known Q&A pair to answer, if there is a safe match
          suggestions : up to 3 known questions about the closest conditions
        """
        # Keep the user's words AND add the long form of abbreviations
        # ("uti" -> also "urinary tract infection"; the data uses both styles)
        text = text + " " + " ".join(ALIASES[w] for w in words(text) if w in ALIASES)
        user = set(words(text)) - FILLER

        # 1. Score every known condition:
        #    coverage  = how much of the CONDITION's name the user mentioned
        #    precision = how much of what the user said belongs to the condition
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

        # Suggest only conditions that share a DISTINCTIVE word with the
        # question (not just "syndrome" or "type 1")
        suggestions = [questions_about(name)[0]
                       for c, _, distinctive, name in scored if distinctive or c >= ANSWER_THRESHOLD][:3]

        if not scored or scored[0][0] < ANSWER_THRESHOLD:
            return None, suggestions                 # condition not recognised

        # 2. Best condition found. Which KIND of question did the user ask?
        #    Remove the condition's own words first, so "HEREDITARY pancreatitis"
        #    isn't mistaken for a question about inheritance.
        name = scored[0][3]
        rest = " ".join(w for w in words(text) if w not in self.names[name])
        wanted = question_type(rest)
        known = self.conditions[name]

        if wanted is None:                           # e.g. "I have a headache"
            wanted = "information"                   #  -> the general "what is it" answer
        if wanted in known:
            return known[wanted], suggestions

        # Right condition, but we don't have that KIND of answer:
        # suggest the questions we DO have about it.
        return None, questions_about(name)[:3]
