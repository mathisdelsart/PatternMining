<div align="center">

# Sequential Pattern Mining

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

*Sequential pattern mining and pattern-based classification with SPADE and WRAcc.*

[Features](#features) • [Quick Start](#quick-start) • [Classification](#classification)

</div>

---

## About

Sequential pattern discovery and pattern-based classification combining:

- **SPADE** — Sequential Pattern Discovery using Equivalence classes
- **WRAcc** — Weighted Relative Accuracy for supervised mining
- **Pattern-based Classifier** — Decision trees using patterns as features
- **Sequential Covering** — Iterative rule learning with Information Gain

---

## Features

- Efficient mining with vertical database format
- Supervised pattern discovery (WRAcc, Information Gain)
- Pattern-based classification with Scikit-learn
- K-fold cross-validation
- Comprehensive visualization

---

## Structure

```
sequential-patterns/
├── spade.py                    # Main SPADE implementation
├── src/
│   ├── classifier.py           # Pattern-based classifier
│   ├── wracc.py                # WRAcc supervised mining
│   ├── information_gain.py     # Information Gain mining
│   └── sequential_covering.py  # Sequential covering
├── plot/                       # Visualization scripts
├── datasets/                   # Sequence datasets
├── results/                    # Mining results
└── figures/                    # Generated plots
```

---

## Quick Start

### Prerequisites

```bash
pip install numpy pandas scikit-learn matplotlib
```

### Mine frequent sequences

```bash
python spade.py datasets/Protein/PKA_group15.txt datasets/Protein/SRC1521.txt 20
```

**Parameters:**
- `pos_file` — Positive examples
- `neg_file` — Negative examples
- `k` — Number of top patterns

### Run classification

```bash
python src/classifier.py datasets/Protein/PKA_group15.txt datasets/Protein/SRC1521.txt 20
```

---

## Classification

The classifier workflow:

1. **Mine patterns** — Extract top-k using SPADE or WRAcc
2. **Create features** — Binary matrix (pattern present/absent)
3. **Train model** — Decision tree on pattern features
4. **Evaluate** — K-fold cross-validation

### Compare mining strategies

```python
from src.classifier import Classifier

classifier = Classifier(pos_file, neg_file)
acc_spade = classifier.cross_validate(k=20, mining_type='spade')
acc_wracc = classifier.cross_validate(k=20, mining_type='wracc')
```

---

## Visualization

```bash
python plot/accuracy_classifier.py datasets/Protein/PKA_group15.txt datasets/Protein/SRC1521.txt
python plot/common_patterns.py
```

Generates:
- Accuracy comparison (SPADE vs WRAcc)
- Common patterns analysis
- Execution time plots

---

## Dataset Format

Sequence files with element indices:

```
A 1
B 2
C 3

D 1
E 2
```

Empty lines separate sequences. Each line: `<element> <position>`

---