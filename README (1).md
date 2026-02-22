# CS5760 – Natural Language Processing  
## Homework 2

**Student:** Sai Charan Reddy Chitla  
**University:** University of Central Missouri  
**Department:** Computer Science & Cybersecurity  
**Course:** CS5760 – Natural Language Processing  
**Semester:** Spring 2026  

---

## Repository Structure

```
├── README.md                   ← This file
├── q5_confusion_matrix.py      ← Q5: Evaluation metrics from confusion matrix
└── bigram_language_model.py    ← Part II Q1: Bigram language model
```

---

## Q5 – Evaluation Metrics from a Multi-Class Confusion Matrix

**File:** `q5_confusion_matrix.py`

### Description
Implements per-class, macro-averaged, and micro-averaged precision and recall for a 3-class (Cat / Dog / Rabbit) classification system given the following confusion matrix:

|                | Gold: Cat | Gold: Dog | Gold: Rabbit |
|----------------|-----------|-----------|--------------|
| **Pred: Cat**  | 5         | 10        | 5            |
| **Pred: Dog**  | 15        | 20        | 10           |
| **Pred: Rabbit** | 0       | 15        | 10           |

### Results

| Class  | Precision | Recall |
|--------|-----------|--------|
| Cat    | 0.2500    | 0.2500 |
| Dog    | 0.4444    | 0.4444 |
| Rabbit | 0.4000    | 0.4000 |

| Metric | Precision | Recall |
|--------|-----------|--------|
| Macro  | 0.3648    | 0.3648 |
| Micro  | 0.3889    | 0.3889 |

### How to Run
```bash
pip install numpy
python q5_confusion_matrix.py
```

---

## Part II Q1 – Bigram Language Model

**File:** `bigram_language_model.py`

### Description
Implements a bigram language model trained on a small corpus using Maximum Likelihood Estimation (MLE). The program:

1. Reads the training corpus (3 sentences with `<s>` / `</s>` boundary markers)
2. Computes unigram and bigram counts
3. Estimates MLE bigram probabilities: `P(w2 | w1) = C(w1, w2) / C(w1)`
4. Calculates the probability of any tokenised sentence
5. Tests on both target sentences and reports which the model prefers

### Training Corpus
```
<s> I love NLP </s>
<s> I love deep learning </s>
<s> deep learning is fun </s>
```

### Results

| Sentence | Probability |
|----------|-------------|
| `<s> I love NLP </s>` | 0.3333 |
| `<s> I love deep learning </s>` | 0.1667 |

**Model preference:** S1 (`<s> I love NLP </s>`) — higher probability because S2 has one extra bigram transition (`P(</s>|learning) = 0.5`) that halves its probability.

### How to Run
```bash
python bigram_language_model.py
```
No additional packages required (uses Python standard library only).

---

## Part I – Written Answers Summary

### Q1 – Naïve Bayes Document Classification
- Computed smoothed likelihoods for *"predictable no fun"* using Add-1 smoothing
- Score(+) ≈ 0.0000560 > Score(−) ≈ 0.0000328 → **assigned: Positive class**

### Q2 – Harms of Classification
1. **Representational harm:** Kiritchenko & Mohammad (2018) showed sentiment classifiers assign more negative scores to sentences about minority groups — bias is embedded in how the model represents different groups.
2. **Censorship risk:** Dixon et al. (2018) found that identity terms like "gay" or "Black" are over-flagged as toxic, silencing legitimate speech from marginalized communities.
3. **AAE / Indian English:** Classifiers trained on Standard American English fail on dialect-specific features (e.g., habitual *be*, zero copula) that are absent from training data.

### Q3 – Bigram Probabilities & Zero-Probability Problem
- **P(S1)** = (2/3) × 1 × (1/2) × 1 = **1/3 ≈ 0.3333**
- **P(S2)** = (2/3) × 1 × (1/2) × 1 × (1/2) = **1/6 ≈ 0.1667** → S1 is more probable
- **P(noodle | ate) MLE** = 0 → zero probability breaks sentence probability and perplexity
- **Laplace smoothed:** P(noodle | ate) = 1/(12+10) = **1/22 ≈ 0.0455**

### Q4 – Backoff Model
- **P(cats | I, like)** = C(I, like, cats) / C(I, like) = 1/2 = **0.5**
- **P(dogs | You, like):** trigram count = 0 → back off to bigram P(dogs | like) = 1/3 ≈ **0.333**
- **Why backoff?** Small corpora yield many zero trigram counts; backoff avoids zero probabilities by using lower-order estimates.

### Q5 – Evaluation Metrics
See `q5_confusion_matrix.py` for full implementation and results above.

---

## Requirements

| File | Dependencies |
|------|-------------|
| `q5_confusion_matrix.py` | `numpy` |
| `bigram_language_model.py` | None (standard library) |
