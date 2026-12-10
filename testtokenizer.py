from tokenizer import Tokenizer

# 4 rows / samples of text
samples = [
    "What is the fee?",
    "How do I pay the fee?",
    "When is the last date?",
    "Can I pay online?",
]

tok = Tokenizer()
tok.build_vocab(samples)
tok.save("vocab.json")
