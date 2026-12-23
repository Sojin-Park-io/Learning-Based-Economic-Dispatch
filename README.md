# Learning-Based Economic Dispatch

Primal-dual learning for economic dispatch, implemented from scratch in NumPy.

> 📝 **Study code.** This repository is practice code written to study learning-based optimization. It is a small-scale exercise on toy and IEEE test systems, not a validated research implementation or production software.

**Author:** Sojin Park

## 🎯 Goal

In this repository a neural network learns to solve Economic dispatch (ED) without labelled optimal solutions.

The network maps demand to generator outputs and is trained directly on the Lagrangian of the ED problem. The network weights follow gradient descent, and the multiplier of the power-balance constraint is updated by dual ascent. At convergence the network output approaches the optimal dispatch and the multiplier approaches the system marginal price.

Forward and backward propagation are written by hand, with no deep-learning framework.

## 📂 Repository Contents

| Folder | Language | Contents |
|---|---|---|
| [`pdl_numpy/`](pdl_numpy) | Python | Primal-dual learning for ED on a 3-generator toy system and the IEEE 30-bus system |
| [`reference_solution_matpower/`](reference_solution_matpower) | MATLAB | Reference ED solutions (dispatch and marginal price) used to check the learned solution |

## 🛠️ Requirements

- **Python 3** with `numpy`, `pandas`, `openpyxl`, `matplotlib`, `scikit-learn`, `scipy`
- **MATLAB** with [MATPOWER](https://matpower.org) (including MOST) and Gurobi, only for regenerating the reference solutions

## 🚀 Quick Start

```bash
cd pdl_numpy
python toy3gen_ed_pdl_single_lambda.py   # no data files needed
python ieee30_ed_pdl_single_lambda.py    # reads data/*.xlsx
```

## ▶️ Run Order

The Python scripts can be run straight away; MATLAB is not needed.

1. **Run the learning code.** The scripts in `pdl_numpy/` compare what the network learned with a solver's answer. That answer is stored in `pdl_numpy/data/` and ships with the repository.
2. **Optional: rebuild the solver's answer.** The files in `pdl_numpy/data/` were produced by the MATLAB script in `reference_solution_matpower/`. Run it only if you want to change the test case (costs, limits or load); then copy the `Input_*.xlsx` and `Output_*.xlsx` files it writes into `pdl_numpy/data/`.
