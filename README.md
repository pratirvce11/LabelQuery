<div align="center">

# 🎬 LabelQuery

**Read a short movie question. Predict every relation the user is asking about.**

A bag-of-words MLP that maps movie-domain user queries to knowledge-base relations.  
One query can have **several relations**, or **none**.

[![Test F1](https://img.shields.io/badge/Test%20weighted%20F1-0.900-2a9d8f?style=for-the-badge)](hw1/hw1_technical_report.pdf)
[![Val F1](https://img.shields.io/badge/Val%20weighted%20F1-0.924-1f3a5f?style=for-the-badge)](hw1/experiments/results.csv)
[![Target](https://img.shields.io/badge/Homework%20target-0.75-c45c26?style=for-the-badge)](#-results)
[![Task](https://img.shields.io/badge/Task-multi--label-6c5ce7?style=for-the-badge)](#-what-labelquery-does)
[![Input](https://img.shields.io/badge/Input-942--d%20BoW-0984e3?style=for-the-badge)](#-from-a-sentence-to-numbers)
[![Model](https://img.shields.io/badge/Model-512--256--128%20MLP-e17055?style=for-the-badge)](#-model-architecture)

📄 [Technical report](hw1/hw1_technical_report.pdf) · 📊 [27-run results](hw1/experiments/results.csv) · 🧠 [Model code](hw1/model.py)

</div>

---

## 📚 Table of contents

1. [What LabelQuery does](#-what-labelquery-does)
2. [A 30-second picture](#-a-30-second-picture)
3. [The dataset](#-the-dataset)
4. [From a sentence to numbers](#-from-a-sentence-to-numbers)
5. [How labels are stored](#-how-labels-are-stored)
6. [Model architecture](#-model-architecture)
7. [Training and evaluation](#-training-and-evaluation)
8. [Hyper-parameter search](#-hyper-parameter-search)
9. [Learning curves](#-learning-curves)
10. [Results](#-results)
11. [What we infer, and how to make it better](#-what-we-infer-and-how-to-make-it-better)
12. [Quick start](#-quick-start)
13. [Repository map](#-repository-map)
14. [Design choices at a glance](#-design-choices-at-a-glance)

---

## 🎯 What LabelQuery does

LabelQuery is a **multi-label relation classifier**.  
A user types a short movie question. The system decides which knowledge-base relations that question is asking for.

| User query | Predicted relations | Why |
|---|---|---|
| Who directed Forrest Gump? | `movie.directed_by` | one clear relation |
| What character did Tom Hanks play in Apollo Thirteen? | `movie.starring.actor` **and** `movie.starring.character` | two relations in one question |
| Show me information about movie | `none` | no tracked relation |

> 💡 **Why this is not ordinary classification**  
> Softmax would force the model to pick **one** winner. LabelQuery treats each relation as its own yes/no question, so a query can light up two labels, one label, or zero labels.

The selected model scores **0.900 weighted F1** on the provided test set, well above the homework target of **0.75**. Exact match on that same test set is **196 / 223 = 0.879**.

---

## 🗺️ A 30-second picture

```mermaid
flowchart LR
    Q["📝 User query"] --> P["🔤 Tokenize + lemmatize"]
    P --> V["📦 942 word counts"]
    V --> L["📉 log(1 + count)"]
    L --> M["🧠 MLP 512 → 256 → 128"]
    M --> O["🏷️ 19 yes/no logits"]
    O --> R["✅ Relations with logit > 0"]

    style Q fill:#1f3a5f,color:#fff,stroke:#1f3a5f
    style P fill:#2a6f7f,color:#fff,stroke:#2a6f7f
    style V fill:#0984e3,color:#fff,stroke:#0984e3
    style L fill:#6c5ce7,color:#fff,stroke:#6c5ce7
    style M fill:#e17055,color:#fff,stroke:#e17055
    style O fill:#c45c26,color:#fff,stroke:#c45c26
    style R fill:#2a9d8f,color:#fff,stroke:#2a9d8f
```

The model never reads raw English. It reads a **count vector**, then emits one score per relation.

---

## 📂 The dataset

The splits are small and the questions are short. Training queries average about **6 words**, with a maximum of **21**.

| Split | Queries | No relation | Two or more labels |
|---|---:|---:|---:|
| 🟢 Train | 1,776 | 248 (14%) | 148 |
| 🟡 Validation | 222 | 26 | 23 |
| 🔵 Test | 223 | 35 | 19 |

There are **19 label names**. The name `none` is special: it means “no positive relation.”

### Label imbalance

Director and cast questions are common. Music, filming locations, and date of birth appear only a handful of times.

![Training label frequency](docs/figures/label_frequency.png)

| Frequent labels | Count | Rare labels | Count |
|---|---:|---|---:|
| `movie.starring.actor` | 275 | `movie.starring.character` | 14 |
| `movie.directed_by` | 266 | `actor.gender` | 9 |
| `none` | 248 | `person.date_of_birth` | 5 |
| `movie.country` | 162 | `gr.amount` | 4 |
| `movie.rating` | 160 | `movie.locations` | 3 |
| `movie.language` | 158 | `movie.music` | 3 |

> ⚠️ **Weighted F1 follows the frequent labels.**  
> A model can miss every `movie.starring.character` test example and still score **0.900**, because that label is rare. That is why later sections also look at exact-match errors, not only the headline score.

---

## 🔢 From a sentence to numbers

![Input pipeline](docs/figures/input_flow.png)

### Worked example

**Raw query**

```text
What character did Tom Hanks play in Apollo Thirteen?
```

**After lemmatization**

```text
What character do Tom Hank play in Apollo Thirteen ?
```

**Active bag-of-words features**

```text
apollo, character, do, in, play, thirteen, tom, what
```

Three things to notice:

1. **Word order disappears.** “who directed X” and “X directed who” look almost the same.
2. **The lemmatizer rewrites names.** `Hanks` becomes `hank`, and `directed` becomes `direct`.
3. **The vocabulary is frozen after training.** It was fit only on the training split. Words that appear in more than 95% of documents are dropped. That leaves **942** features.

### Why bag-of-words is enough here

Many queries are formulaic. Words such as `director`, `budget`, `rating`, and `language` are strong cues. The homework also forbids pretrained embeddings, so a count vector plus a multilayer perceptron is the intended baseline.

### Why log-scale the counts

Raw counts are usually 0 or 1, but a repeated word would otherwise enter the first layer with a larger magnitude than every other feature.

| Count | `log(1 + count)` |
|---:|---:|
| 0 | 0.000 |
| 1 | 0.693 |
| 2 | 1.099 |

`log1p` keeps a missing word at 0 and compresses larger counts. This scaling happens **inside the model**. It is not part of the saved vectorizer.

---

## 🏷️ How labels are stored

Each query becomes a **multi-hot** vector of length 19.

| Query type | Stored target |
|---|---|
| one relation | a single `1` in that label’s slot |
| two relations | two `1`s |
| `none` | all zeros |

The model never emits a separate `none` class. Predicting **no** positive relation is how `none` is represented.

```text
labels:     [actor, director, character, ..., rating]
"none"   -> [  0  ,    0    ,     0    , ...,   0  ]
actor+char -> [  1  ,    0    ,     1    , ...,   0  ]
```

---

## 🧠 Model architecture

![Selected network architecture](docs/figures/architecture_flow.png)

The selected model is a feed-forward MLP. It reads 942 numbers and writes **19 logits**, one per relation.

Each hidden block does the same four jobs:

```text
Linear  →  LayerNorm  →  ReLU  →  Dropout 0.5
```

| Piece | What it does, in plain language |
|---|---|
| **Linear** | Mixes the incoming features into a new set of hidden units |
| **LayerNorm** | Rescales activations so later layers see a stabler range |
| **ReLU** | Keeps positive signals and zeros negative ones, which lets the network learn nonlinear word combinations |
| **Dropout 0.5** | Randomly silences half of the hidden units during training so the network cannot rely on one brittle pathway. Dropout is off at evaluation time |

| Stage | Width | Role |
|---|---:|---|
| Input | 942 | Bag-of-words counts after lemmatization |
| `log(1+x)` | 942 | Compresses repeated-word counts |
| Hidden block 1 | 512 | Linear, layer norm, ReLU, dropout 0.5 |
| Hidden block 2 | 256 | Same block pattern, narrower |
| Hidden block 3 | 128 | Same block pattern, narrower again |
| Output | 19 | One logit per relation; no softmax |

The selected network has **651,283** trainable parameters.  
A relation is predicted when its **logit > 0**, which is the same as a sigmoid probability above **0.5**.

---

## 🚂 Training and evaluation

![Training flow](docs/figures/training_flow.png)

```mermaid
flowchart TD
    A["Shuffle 32 queries"] --> B["Forward pass: 19 logits"]
    B --> C["BCEWithLogitsLoss"]
    C --> D["Adam update"]
    D --> E["End of epoch: loss + weighted F1"]
    E --> F{"Validation F1 improved?"}
    F -->|yes| G["Save checkpoint"]
    F -->|no for 8 epochs| H["Stop and restore best weights"]
    G --> A

    style A fill:#1f3a5f,color:#fff
    style C fill:#c45c26,color:#fff
    style D fill:#6c5ce7,color:#fff
    style G fill:#2a9d8f,color:#fff
    style H fill:#e17055,color:#fff
```

### Why binary cross-entropy

Multi-class cross-entropy assumes exactly one correct class. That assumption fails here: **148** training queries have more than one relation, and **248** have none.  
`BCEWithLogitsLoss` scores each of the 19 outputs as its own yes/no problem. Using logits directly is numerically stabler than applying a sigmoid and then taking a logarithm.

### Why Adam, batch size 32, and weight decay 0.0001

- **Adam** adapts the step size per parameter and is a strong default for a first MLP on count vectors.
- The dataset has only 1,776 training examples, so a batch of **32** gives about **56 updates per epoch**.
- Weight decay **0.0001** is a light L2 penalty. Dropout and early stopping do more of the regularization work.

### Why early stopping watches validation F1

The official metric is **weighted F1**, not loss. After every epoch the trainer keeps a copy of the weights whenever validation F1 improves by more than `0.0001`. If eight consecutive epochs fail to improve it, training stops and the best saved weights are restored.

The selected run reached its best validation F1 at **epoch 43** and stopped at **epoch 51**.

---

## 🔍 Hyper-parameter search

The search varied **three** factors with **three** values each: **27 combinations**.

| Axis | Values |
|---|---|
| Learning rate | `0.01`, `0.001`, `0.0003` |
| Dropout | `0.0`, `0.3`, `0.5` |
| Architecture | small `[256]`, medium `[512, 256]`, deep `[512, 256, 128]` |

Every run used the same seed, batch size, optimizer, weight decay, and early-stopping rule.

### Learning rate

![Mean F1 by learning rate](docs/figures/lr_means.png)

| Learning rate | Mean val F1 | Mean test F1 | Mean epochs | Reading |
|---|---:|---:|---:|---|
| 0.01 | 0.888 | 0.893 | 25.2 | Fast, but noisier validation loss |
| **0.001** | **0.904** | **0.911** | **24.7** | Best average score |
| 0.0003 | 0.900 | 0.910 | 33.4 | Stable, slower, no better than 0.001 |

`0.001` was preferred because it had the best mean validation F1 and the best mean test F1.  
`0.01` trained in a similar number of epochs, but each update was large enough to jump past a good setting, so the validation curve jittered.  
`0.0003` needed about 33 epochs instead of 25 and did not beat `0.001`.

### Dropout

Mean validation F1 was **0.899**, **0.897**, and **0.896** for dropout `0`, `0.3`, and `0.5`. On average, dropout barely changed the score. It still mattered for the selected architecture:

| Deep network | Validation F1 |
|---|---:|
| dropout 0.0 | 0.892 |
| dropout 0.5 | **0.924** |

Extra depth added capacity. Higher dropout kept that capacity from memorizing the 1,776 training queries.

### Architecture

![Mean F1 by architecture](docs/figures/arch_means.png)

| Architecture | Mean val F1 | Mean test F1 |
|---|---:|---:|
| Small `[256]` | 0.894 | 0.907 |
| Medium `[512, 256]` | **0.906** | 0.909 |
| Deep `[512, 256, 128]` | 0.893 | 0.899 |

The medium network was the most reliable **on average**. The deep network had the **single best validation run**, but only when paired with strong dropout.  
Model selection used **validation F1**, not test F1. That is why the saved model is the deep network with learning rate `0.001` and dropout `0.5`, even though one small run scored `0.926` on the provided test set.

---

## 📈 Learning curves

![Selected model learning curves](docs/figures/selected_curves.png)

The first two epochs predict almost nothing, so F1 is 0. By epoch 4, validation F1 is already **0.736**. After that the model is above the homework target, and later epochs mainly refine rare or borderline cases.

Train loss keeps falling after about epoch 10, while validation loss bottoms out and then fluctuates. That gap is the overfitting signal that early stopping is meant to catch. Best validation F1 is **0.924** at epoch 43.

![High learning-rate loss curve](docs/figures/high_lr_curve.png)

The high learning-rate run is the clearest picture of a step size that is too large for the deeper network. Training loss still falls, but validation loss jumps around between roughly **0.043** and **0.065** after the first drop. Final validation F1 is **0.891**, below the selected model.

---

## 🏆 Results

| Split | Weighted F1 |
|---|---:|
| Train | 0.991 |
| Validation | 0.924 |
| **Test** | **0.900** |

Train F1 near 1.0 means the network can fit the training queries. The drop to 0.924 on validation and 0.900 on test is the generalization gap. Every one of the 27 search runs stayed above **0.867** validation F1 and **0.875** test F1.

![Selected model test F1 by label](docs/figures/test_f1.png)

Common labels such as budget, language, producer, and director score above **0.93**. The weak spots are rare labels:

| Label | Test support | Test F1 | What happened |
|---|---:|---:|---|
| `movie.estimated_budget` | 6 | 1.000 | recovered every example |
| `movie.language` | 27 | 0.982 | strong cue words |
| `movie.directed_by` | 35 | 0.944 | common and formulaic |
| `movie.gross_revenue` | 4 | 0.667 | recall 0.50 |
| `movie.starring.character` | 5 | 0.000 | recovered none of the 5 |

<details>
<summary><strong>📋 Full 27-run table, sorted by validation F1</strong></summary>

| LR | Dropout | Arch | Epochs | Train F1 | Val F1 | Test F1 |
|---:|---:|---|---:|---:|---:|---:|
| 0.001 | 0.5 | deep | 51 | 0.991 | **0.924** | 0.900 |
| 0.001 | 0.0 | medium | 28 | 0.999 | 0.919 | 0.919 |
| 0.0003 | 0.5 | medium | 51 | 1.000 | 0.914 | 0.922 |
| 0.0003 | 0.0 | medium | 39 | 1.000 | 0.914 | 0.921 |
| 0.001 | 0.3 | medium | 29 | 0.998 | 0.912 | 0.925 |
| 0.001 | 0.5 | medium | 25 | 0.998 | 0.911 | 0.917 |
| 0.0003 | 0.3 | medium | 33 | 1.000 | 0.910 | 0.921 |
| 0.01 | 0.3 | medium | 22 | 0.971 | 0.904 | 0.875 |
| 0.0003 | 0.3 | deep | 33 | 0.991 | 0.903 | 0.907 |
| 0.0003 | 0.0 | deep | 29 | 0.998 | 0.901 | 0.910 |
| 0.01 | 0.0 | small | 15 | 0.977 | 0.899 | 0.926 |
| 0.01 | 0.3 | small | 16 | 0.978 | 0.897 | 0.909 |
| 0.01 | 0.5 | small | 44 | 0.981 | 0.897 | 0.891 |
| 0.001 | 0.3 | deep | 19 | 0.980 | 0.896 | 0.906 |
| 0.001 | 0.3 | small | 22 | 0.999 | 0.896 | 0.913 |
| 0.001 | 0.0 | small | 15 | 0.995 | 0.895 | 0.897 |
| 0.01 | 0.0 | medium | 19 | 0.988 | 0.894 | 0.894 |
| 0.001 | 0.5 | small | 20 | 0.997 | 0.894 | 0.923 |
| 0.001 | 0.0 | deep | 13 | 0.972 | 0.892 | 0.901 |
| 0.01 | 0.0 | deep | 26 | 0.967 | 0.891 | 0.879 |
| 0.0003 | 0.5 | deep | 37 | 0.971 | 0.891 | 0.909 |
| 0.0003 | 0.0 | small | 21 | 0.993 | 0.889 | 0.897 |
| 0.0003 | 0.5 | small | 31 | 0.995 | 0.889 | 0.905 |
| 0.0003 | 0.3 | small | 27 | 0.996 | 0.887 | 0.902 |
| 0.01 | 0.5 | medium | 22 | 0.949 | 0.876 | 0.888 |
| 0.01 | 0.3 | deep | 30 | 0.943 | 0.869 | 0.882 |
| 0.01 | 0.5 | deep | 33 | 0.930 | 0.867 | 0.895 |

Source: [`hw1/experiments/results.csv`](hw1/experiments/results.csv)

</details>

---

## 🔎 What we infer, and how to make it better

The headline score is strong, but it answers only one question: how well the model recovers the **frequent** relations under weighted F1.

### What the scores imply

- **196 / 223** test queries are exactly right.
- Train / val / test F1 is **0.991 / 0.924 / 0.900**. The remaining gap is generalization to unseen wording.
- All 27 runs cleared the 0.75 target. Further gains are more likely to come from **representation** and **rare-label handling** than from another small change to learning rate or width.
- The saved checkpoint won on validation F1. It is not guaranteed to be the strongest model on a new hidden split.
- Weighted F1 hides rare labels. A later test set with more character, music, or paraphrase queries can score lower even if director and cast questions stay easy.

### What the 27 test errors show

![How the 27 test errors group](docs/figures/error_groups.png)

The errors cluster into a few patterns.

**1. Character questions are the clearest failure.**  
All 5 test queries with `movie.starring.character` were missed, including `han solo` and `who was the tin man in wizard of oz`. Actor appears 275 times in training; character appears 14 times. A name is stored as ordinary vocabulary, and the model has no separate way to treat a proper noun as an entity.

**2. Genre and revenue fail on paraphrase.**  
`search chick flicks` and `find historical movies` never say “genre.” `ticket sales for the movie avengers` never says “revenue” or “gross.”

**3. Multi-label queries often keep the frequent label and drop the second one.**  
Of 19 test queries with two or more labels, **9** were incomplete. Example: `show producers who work for miramax` kept producer and dropped production company.

**4. `none` queries can be pulled in by a strong cue word.**  
`who is bruce willis` became starring actor. `movie directors` became directed-by. The model has no extra check for “this looks like a biography request.”

**5. A few errors are phrase collisions.**  
`brad pitt produced` became starring actor. `gabrielle union come out in` became release date.

| Test query | Gold | Predicted | Likely cause |
|---|---|---|---|
| `han solo` | character | none | name only; rare label |
| `search chick flicks` | genre | none | genre name, no cue word |
| `ticket sales ... avengers` | gross revenue | none | paraphrase of revenue |
| `who is bruce willis` | none | starring actor | person name treated as cast query |
| `brad pitt produced` | produced by | starring actor | actor name outweighs verb |
| `gabrielle union come out in` | starring actor | release date | phrase collision |
| `producers ... miramax` | company + producer | producer | second label dropped |

### Limits of the current design

- The input is a 942-dimensional count vector. Word order and phrase boundaries are discarded.
- Lemmatization can rewrite names, for example `hanks` → `hank`.
- The vocabulary is fit on training text only. An unseen paraphrase is invisible.
- Every label uses the same threshold, `logit > 0`.
- `none` has no output unit. A query is `none` only when every logit stays at or below 0.
- Five labels have 9 or fewer training examples.

### How the system can be made better

These ideas stay inside the homework rule: **no pretrained models and no pretrained embeddings**.

| Change | Errors it targets | Risk |
|---|---|---|
| TF-IDF and bigrams | paraphrase, phrase collisions | larger input; refit vectorizer |
| Keep original proper nouns | names rewritten by the lemmatizer | must match train and test |
| `pos_weight` or oversampling | character, revenue, other rare labels | more false positives on rare labels |
| Per-label thresholds | near-miss logits; `none` false positives | overfit if tuned on test data |
| Hand-built cue features | genre names, `who is`, revenue synonyms | same features needed at eval time |
| Report macro F1 too | hidden rare-label failures | does not change the official score |

**Keep these choices.** The task should stay multi-label, with binary cross-entropy and independent outputs. Learning rate `0.001`, Adam, batch size 32, light weight decay, and early stopping on validation F1 are all supported by the search. If a deeper network is kept, dropout `0.5` should stay with it.

**A practical next experiment:** keep the current training loop, extend the input with TF-IDF and bigrams, add inverse-frequency `pos_weight`, and tune per-label thresholds on validation data.

---

## 🚀 Quick start

```bash
cd hw1
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Download NLTK tokenizer, POS tagger, and WordNet once
python nltk_downloads.py

# Optional: refit the bag-of-words vectorizer
python preprocess.py

# Train the selected architecture
python main.py

# Score best_model.pt on the provided test split
python eval.py

# Reproduce the 27-run search
python experiments.py
```

Useful defaults in `main.py`:

| Flag | Default |
|---|---|
| `--learning_rate` | `0.001` |
| `--dropout` | `0.5` |
| `--hidden_dims` | `512,256,128` |
| `--batch_size` | `32` |
| `--epochs` | `80` |
| `--patience` | `8` |

`eval.py` loads `best_model.pt` through `get_best_model()`, so the saved architecture and the checkpoint must stay matched.

---

## 🗂️ Repository map

```text
LabelQuery/
├── README.md                      ← you are here
├── docs/figures/                  ← plots used in this README
└── hw1/
    ├── model.py                   ← MLP, get_best_model(), predict()
    ├── train.py                   ← training loop and early stopping
    ├── main.py                    ← train the selected model
    ├── preprocess.py              ← lemmatize, vectorize, multi-hot labels
    ├── eval.py                    ← weighted F1 evaluation
    ├── experiments.py             ← 27-run hyper-parameter search
    ├── nltk_downloads.py          ← one-time NLTK data download
    ├── vectorizer.joblib          ← fitted CountVectorizer, 942 features
    ├── best_model.pt              ← selected checkpoint
    ├── data/                      ← train / val / test / labels
    ├── experiments/               ← results tables and per-run histories
    └── hw1_technical_report.pdf   ← long-form technical writeup
```

---

## ✅ Design choices at a glance

| Decision | Choice | Why |
|---|---|---|
| Input | Lemmatized bag-of-words | Short, formulaic queries; provided baseline |
| Count scaling | `log(1 + count)` | Stops repeated words from dominating |
| Task form | Multi-label | A query can have several relations or none |
| Loss | Binary cross-entropy | Each relation is an independent yes/no |
| Output rule | Logit > 0 | Same as probability > 0.5 |
| Optimizer | Adam, lr 0.001 | Best mean validation F1 in the search |
| Batch size | 32 | Enough updates on 1,776 examples |
| Regularization | Dropout 0.5, L2, layer norm | Needed for three hidden layers |
| Stopping | Patience 8 on val F1 | Matches the official metric |
| Model pick | Best validation F1 | Test data reserved for the final estimate |

---

<div align="center">

**LabelQuery** · bag-of-words multi-label relation classification  
Test weighted F1 **0.900** · Exact match **0.879** · No pretrained embeddings

</div>
