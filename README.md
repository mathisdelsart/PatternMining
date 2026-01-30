<div align="center">

# PatternMining

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Data Mining](https://img.shields.io/badge/Data_Mining-Pattern_Discovery-orange?style=flat)](https://en.wikipedia.org/wiki/Data_mining)

*A comprehensive collection of pattern mining algorithms — from frequent itemsets to Bayesian networks.*

[Projects](#projects) • [Quick Start](#quick-start) • [Technologies](#technologies)

</div>

---

## About

This repository contains implementations of three fundamental pattern mining techniques:

- **Frequent Itemset Mining** — Discovering recurring patterns in transactional data
- **Sequential Pattern Mining** — Extracting ordered patterns and classification
- **Bayesian Networks** — Probabilistic inference and missing data imputation

---

## Projects

### [Frequent Itemsets](frequent-itemsets/)

Mining frequent itemsets using **Apriori** and **ECLAT** algorithms.

- Breadth-first (Apriori) and depth-first (ECLAT) approaches
- Support-based candidate pruning
- Performance benchmarking and visualization

### [Sequential Patterns](sequential-patterns/)

Sequential pattern discovery and pattern-based classification.

- **SPADE** algorithm for frequent sequence mining
- **WRAcc** supervised pattern mining
- Pattern-based classifiers with cross-validation

### [Bayesian Networks](bayesian-networks/)

Probabilistic inference for missing data imputation.

- Exact inference through marginalization
- Parameter and structure learning
- Missing value prediction using MAP estimation

---

## Quick Start

```bash
# Clone the repository
git clone https://github.com/mathisdelsart/PatternMining.git
cd PatternMining

# Install dependencies
pip install numpy pandas scikit-learn matplotlib psutil

# Frequent Itemset Mining
python frequent-itemsets/frequent_itemset_miner.py frequent-itemsets/datasets/toy/toy.dat 0.4

# Sequential Pattern Mining
python sequential-patterns/spade.py sequential-patterns/datasets/Protein/PKA_group15.txt sequential-patterns/datasets/Protein/SRC1521.txt 20

# Bayesian Networks
python bayesian-networks/src/bayesiannetwork.py \
    bayesian-networks/data/asia/asia_missing_probabilities.bif \
    bayesian-networks/data/asia/train.csv \
    bayesian-networks/data/asia/test.csv \
    bayesian-networks/data/asia/test_missing.csv \
    output.csv learned.bif 50
```

---

## Technologies

| Technology | Purpose |
|------------|---------|
| Python 3.8+ | Core implementation language |
| NumPy | Numerical computations |
| Pandas | Data manipulation |
| Scikit-learn | Classification models |
| Matplotlib | Visualization |

---

## Repository Structure

```
MiningPatternInData/
├── frequent-itemsets/          # Apriori and ECLAT algorithms
│   ├── frequent_itemset_miner.py
│   ├── src/                    # Algorithm implementations
│   ├── datasets/               # Transactional datasets
│   └── benchmark/              # Performance results
│
├── sequential-patterns/        # SPADE and classification
│   ├── spade.py
│   ├── src/                    # Mining and classification
│   ├── datasets/               # Sequence datasets
│   └── results/                # Mining outputs
│
├── bayesian-networks/          # Probabilistic inference
│   ├── src/                    # BN framework
│   ├── data/                   # Networks and datasets
│   └── results/                # Imputation results
│
└── README.md
```


## Author

<div align="center">

<table>
  <tr>
    <td width="180" align="left">
      <img src="https://img.shields.io/badge/GitHub-mathisdelsart-black?logo=github" valign="middle"/>
    </td>
    <td align="left">
      <strong>Mathis DELSART</strong>
    </td>
  </tr>
  <tr>
    <td width="180" align="left">
      <img src="https://img.shields.io/badge/GitHub-crespina-black?logo=github" valign="middle"/>
    </td>
    <td align="left">
      <strong>Augustin CRESPIN</strong>
    </td>
  </tr>
</table>

</div>

## License

This project is developed for academic purposes as part of university coursework.

---

<div align="center">

**Built for LINFO2364 - Mining Patterns in Data @ UCLouvain** (Universite catholique de Louvain).

</div>