<div align="center">

# Frequent Itemset Mining

[![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Algorithm](https://img.shields.io/badge/Algorithm-Apriori_ECLAT-orange?style=flat)](https://en.wikipedia.org/wiki/Apriori_algorithm)

*Frequent itemset mining with Apriori and ECLAT algorithms.*

[Features](#features) • [Quick Start](#quick-start) • [Benchmarking](#benchmarking)

</div>

---

## About

Implementation of two classical frequent itemset mining algorithms:

- **Apriori** — Breadth-first search with candidate generation
- **ECLAT** — Depth-first search using vertical database format

Both algorithms discover all itemsets appearing in at least a minimum fraction of transactions.

---

## Features

- Multiple algorithm variants (Naive Apriori, Optimized Apriori, ECLAT)
- Support for large-scale transactional datasets
- Automated benchmarking with timing and memory tracking
- Solution verification against expected outputs
- Performance visualization

---

## Structure

```
frequent-itemsets/
├── frequent_itemset_miner.py   # Main solver (Apriori & ECLAT)
├── src/
│   ├── algorithms.py           # Algorithm implementations
│   ├── benchmark.py            # Performance benchmarking
│   ├── checker.py              # Solution verification
│   └── plot_graph.py           # Visualization
├── datasets/                   # Transactional datasets
├── solutions/                  # Expected outputs
├── benchmark/                  # Performance results (CSV)
└── figures/                    # Generated plots
```

---

## Quick Start

### Prerequisites

```bash
pip install numpy pandas matplotlib psutil
```

### Run on a dataset

```bash
python frequent_itemset_miner.py datasets/toy/toy.dat 0.4
```

Output: All frequent itemsets with support ≥ 40%.

### Switch algorithm

Edit `frequent_itemset_miner.py`:

```python
# apriori(filepath, minFrequency)        # Apriori
alternative_miner(filepath, minFrequency)  # ECLAT (default)
```

---

## Benchmarking

### Run automated benchmarks

```bash
cd src && python benchmark.py
```

Generates CSV files with execution time and memory usage.

### Verify solutions

```bash
python src/checker.py solutions/toy/toy_0.4 output.txt
```

---

## Visualization

```bash
cd src && python plot_graph.py
```

Generates comparison plots in `figures/`:
- Execution time (Apriori vs ECLAT)
- Memory usage analysis
- Candidate generation statistics

---

## Dataset Format

One transaction per line, items separated by spaces:

```
1 2 3
1 3 4
2 3 5
```

---