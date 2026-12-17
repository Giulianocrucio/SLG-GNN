# SLG2 GraphGym: Super Line Graph of Index 2

This repository contains the implementation and experimental evaluation for
the Master's thesis on [Higher-Order Graph Neural Networks via the Super Line Graph Transformation](https://thesis.unipd.it/handle/20.500.12608/115830),
with a focus on $L_2(G)$.

**Definition.** Given $G=(V,E)$, the super line graph of index $k$ of $G$
is $L_k(G)=(V_{L_k},E_{L_k})$, where
$V_{L_k}=\{A\subseteq E\mid |A|=k\}$.
Two distinct nodes $A,B\in V_{L_k}$ are adjacent if there exist distinct
edges $e\in A$ and $f\in B$ that share an endpoint in $G$.

It extends the [GraphGym repository](https://github.com/snap-stanford/GraphGym) with:

1. Exact and implicit $L_2$ and $L_3$ graph transformations and degree invariants.
2. Enriched Weisfeiler-Leman invariants: $\mathrm{WL}(L_2(G))$,
   $\mathrm{WL}(L_2(\mathrm{WL}(G)))$, and
   $\mathrm{WL}\text{-}L_2\mathrm{degree}$.
3. Expressivity benchmarks on Seeliger et al. (995 graphs) and BREC (400 pairs).
4. SLG-based graph neural networks.


##  Experiments

### Algorithmic Expressivity and Timing (`stat/`)

```bash
# Compare the 4x4 Rook and Shrikhande graphs
python stat/graph_comparison_experiment.py

# Run the 995-graph collision experiment
python stat/collisions_experiment.py

# Run BREC expressivity, timings, and plots
python stat/brec_experiment.py
```

Each script prints its results and writes a text summary under `stat/results/`.

### Deep-Learning Graph Tasks (`run/`)

```bash
# Run a selected model configuration
python run/experiment.py run --dataset zinc --model slg_sgc --repeat 3

# Run a selected substructure-counting configuration
python run/experiment.py run --dataset substructure_dataset1 --task triangle --model slg2_static_sgc --repeat 3

# Reproduce the complete reported grid on HPC
python run/experiment.py reproduce --repeat 3
```

See `graphgym\contrib\network\README.md` for details.

## Installation

The reference installation uses Linux, Python 3.7, and CPU-only PyTorch. A
C++17 compiler is required for the native extensions.

```bash
git clone https://github.com/Giulianocrucio/SLG-GNN.git
cd SLG-GNN

conda create -n graphgym python=3.7
conda activate graphgym
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

The pinned CPU environment can run every workflow. For GPU training on an HPC
system, install the PyTorch 1.12.1 and PyG extension wheels matching the CUDA
version provided by the cluster instead of the CPU wheels pinned in
`requirements.txt`.


## GraphGym

This project is based on GraphGym, introduced in *[Design Space for Graph
Neural Networks](https://arxiv.org/abs/2011.08843)* (You, Ying, and Leskovec,
NeurIPS 2020 Spotlight).

- [Original GraphGym repository](https://github.com/snap-stanford/GraphGym)

