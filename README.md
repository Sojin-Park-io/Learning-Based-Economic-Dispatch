# Learning-Based Economic Dispatch

Primal-dual learning for economic dispatch, implemented from scratch in NumPy.

**Author:** Sojin Park

## 🎯 Goal

Economic dispatch (ED) is usually solved by an optimization solver. In this repository a neural network learns to solve it **without labelled optimal solutions**.

The network maps demand to generator outputs and is trained directly on the Lagrangian of the ED problem. The network weights follow gradient descent, and the multiplier of the power-balance constraint is updated by dual ascent. At convergence the network output approaches the optimal dispatch and the multiplier approaches the system marginal price.

Forward and backward propagation are written by hand, with no deep-learning framework.

## 📂 Repository Contents

| Folder | Language | Contents |
|---|---|---|
| 🧮 [`pdl_numpy/`](pdl_numpy) | Python | Primal-dual learning for ED on a 3-generator toy system and the IEEE 30-bus system |
| 📐 [`reference_solution_matpower/`](reference_solution_matpower) | MATLAB | Reference ED solutions (dispatch and marginal price) used to check the learned solution |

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

1. `pdl_numpy/` runs on its own: the reference data it needs is already in `pdl_numpy/data/`.
2. To regenerate that data, run the scripts in `reference_solution_matpower/` in MATLAB and copy the `Input_*.xlsx` / `Output_*.xlsx` files they write into `pdl_numpy/data/`.
