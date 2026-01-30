<div align="center">

# Bayesian Networks

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![ML](https://img.shields.io/badge/Probabilistic_ML-Bayesian-9cf?style=flat)](https://en.wikipedia.org/wiki/Bayesian_network)

*Probabilistic inference and learning with Bayesian Networks for missing data imputation.*

[Features](#features) • [Quick Start](#quick-start) • [Learning](#learning)

</div>

---

## About

A complete Bayesian Network framework for probabilistic reasoning:

- **Exact Inference** — Marginal probabilities through variable elimination
- **Parameter Learning** — Maximum Likelihood Estimation with Laplace smoothing
- **Structure Learning** — Local search with BIC/AIC scoring
- **Missing Data Imputation** — MAP estimation for missing values

---

## Features

- Full CPT management and manipulation
- Exact inference through marginalization
- MLE parameter estimation from data
- Hill-climbing structure learning
- Automated missing value imputation
- BIF format support

---

## Structure

```
bayesian-networks/
├── src/
│   ├── bayesiannetwork.py      # Main BN implementation
│   └── plot.py                 # Accuracy visualization
├── data/                       # Datasets with networks
│   ├── asia/
│   ├── alarm/
│   ├── sachs/
│   ├── sprinkler/
│   ├── water/
│   └── andes/
└── results/                    # Imputation results
```

---

## Quick Start

### Prerequisites

```bash
pip install numpy pandas matplotlib
```

### Run missing value imputation

```bash
python src/bayesiannetwork.py \
    data/asia/asia_missing_probabilities.bif \
    data/asia/train.csv \
    data/asia/test.csv \
    data/asia/test_missing.csv \
    output_predictions.csv \
    learned_network.bif \
    50
```

**Parameters:**
1. Input BIF file (network structure)
2. Training data (CSV)
3. Test data with ground truth (CSV)
4. Test data with missing values (CSV)
5. Output predictions file
6. Learned network output (BIF)
7. Maximum iterations for structure learning

---

## Learning

### Parameter Learning

Estimate CPT parameters from data:

```python
from src.bayesiannetwork import BayesianNetwork

bn = BayesianNetwork("structure.bif")
bn.learn_parameters("train.csv", smoothing=True, alpha=1)
bn.write("learned_network.bif")
```

### Structure Learning

Discover network structure:

```python
bn = BayesianNetwork("empty_structure.bif")
learned_bn = bn.learn_structure("train.csv", max_iterations=100, criterion='bic')
```

Uses hill-climbing with:
- Local moves: add, remove, reverse edges
- Scoring: BIC, AIC, or log-likelihood
- Acyclicity constraint enforcement

---

## Imputation

Pipeline:

1. **Learn parameters** from training data
2. **Optionally learn structure**
3. **Compute marginals** for missing values
4. **Assign MAP estimate** (most probable value)

---

## Dataset Format

### BIF (Network)

```
variable A {
  type discrete [ 2 ] { true, false };
}
probability ( A | B ) {
  (true) 0.9 0.1;
  (false) 0.3 0.7;
}
```

### CSV (Data)

```csv
A,B,C
true,false,true
false,,true
```

Empty cells represent missing values.

---

## Included Datasets

| Dataset | Variables | Description |
|---------|-----------|-------------|
| Asia | 8 | Medical diagnosis |
| Alarm | 37 | Patient monitoring |
| Sachs | 11 | Protein signaling |
| Sprinkler | 4 | Causal reasoning |
| Water | 32 | Environmental model |
| Andes | 223 | Large-scale network |

---