"""
CS5760 - Natural Language Processing
Homework 2 - Part II Q1: Bigram Language Model Implementation
Student: Sai Charan Reddy Chitla
University of Central Missouri
Spring 2026
"""

from collections import defaultdict

# ─────────────────────────────────────────────────────────────
# Training Corpus
# Each sentence is tokenised and wrapped with boundary markers
# ─────────────────────────────────────────────────────────────
corpus = [
    ["<s>", "I", "love", "NLP", "</s>"],
    ["<s>", "I", "love", "deep", "learning", "</s>"],
    ["<s>", "deep", "learning", "is", "fun", "</s>"],
]

# ─────────────────────────────────────────────────────────────
# Step 1: Compute Unigram and Bigram Counts
# ─────────────────────────────────────────────────────────────
unigram_counts = defaultdict(int)   # C(w)
bigram_counts  = defaultdict(int)   # C(w1, w2)

for sentence in corpus:
    for i, word in enumerate(sentence):
        unigram_counts[word] += 1
        # Add bigram (word, next_word) for every consecutive pair
        if i < len(sentence) - 1:
            bigram_counts[(word, sentence[i + 1])] += 1

print("=" * 50)
print("Unigram Counts")
print("=" * 50)
for word, count in sorted(unigram_counts.items()):
    print(f"  {word:<12} {count}")

print()
print("=" * 50)
print("Bigram Counts")
print("=" * 50)
for (w1, w2), count in sorted(bigram_counts.items()):
    print(f"  ({w1}, {w2}){' ' * (22 - len(w1) - len(w2))} {count}")

# ─────────────────────────────────────────────────────────────
# Step 2: MLE Bigram Probability
# P(w2 | w1) = C(w1, w2) / C(w1)
# ─────────────────────────────────────────────────────────────
def bigram_prob(w1, w2):
    """Return the MLE probability P(w2 | w1)."""
    if unigram_counts[w1] == 0:
        return 0.0
    return bigram_counts[(w1, w2)] / unigram_counts[w1]

# ─────────────────────────────────────────────────────────────
# Step 3: Sentence Probability
# P(s) = product of P(w_i | w_{i-1}) for all consecutive pairs
# ─────────────────────────────────────────────────────────────
def sentence_prob(tokens):
    """
    Calculate the bigram probability of a tokenised sentence.
    Returns (probability, list_of_step_strings).
    """
    prob  = 1.0
    steps = []

    for i in range(len(tokens) - 1):
        w1, w2 = tokens[i], tokens[i + 1]
        p = bigram_prob(w1, w2)
        steps.append(f"P({w2}|{w1}) = {p:.4f}")
        prob *= p

    return prob, steps

# ─────────────────────────────────────────────────────────────
# Step 4: Test on Both Sentences
# ─────────────────────────────────────────────────────────────
s1 = ["<s>", "I", "love", "NLP", "</s>"]
s2 = ["<s>", "I", "love", "deep", "learning", "</s>"]

p1, steps1 = sentence_prob(s1)
p2, steps2 = sentence_prob(s2)

print()
print("=" * 50)
print("Sentence Probabilities")
print("=" * 50)

print(f"\nS1: {' '.join(s1)}")
print(f"  Steps : {' × '.join(steps1)}")
print(f"  P(S1) = {p1:.4f}")

print(f"\nS2: {' '.join(s2)}")
print(f"  Steps : {' × '.join(steps2)}")
print(f"  P(S2) = {p2:.4f}")

# ─────────────────────────────────────────────────────────────
# Step 5: Which Sentence Does the Model Prefer?
# ─────────────────────────────────────────────────────────────
print()
print("=" * 50)
print("Model Preference")
print("=" * 50)

if p1 > p2:
    print(f"  The model prefers S1  (P = {p1:.4f}  vs  P = {p2:.4f})")
    print("  Reason: S1 has fewer bigram transitions, avoiding the extra")
    print("  factor P(</s>|learning) = 0.5 that halves the probability of S2.")
elif p2 > p1:
    print(f"  The model prefers S2  (P = {p2:.4f}  vs  P = {p1:.4f})")
else:
    print(f"  Both sentences are equally probable  (P = {p1:.4f})")
