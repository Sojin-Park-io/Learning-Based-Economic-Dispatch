<div align="center">

# 🧠 Learning-Based Economic Dispatch

### Can a neural network learn economic dispatch without being shown the answers?

**Primal-dual learning for economic dispatch, written from scratch in NumPy**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![Method](https://img.shields.io/badge/Method-primal--dual%20learning-6f42c1)
![Framework](https://img.shields.io/badge/Framework-NumPy%20only-013243?logo=numpy&logoColor=white)
![System](https://img.shields.io/badge/System-IEEE%2030--bus%20%7C%203--gen%20toy-0969da)
![Reference](https://img.shields.io/badge/Reference-MATPOWER%20%2F%20MOST-e36209)

**Sojin Park**

[🧮 PDL code](pdl_numpy) · [📐 Reference solutions](reference_solution_matpower)

</div>

---

## 🎯 Goal

Economic dispatch (ED) is usually solved by an optimization solver. Here a neural network learns to solve it **without labelled optimal solutions**:

> The network maps demand to generator outputs and is trained directly on the Lagrangian of the ED problem. Network weights follow gradient descent, and the multiplier of the power-balance constraint is updated by dual ascent.

At convergence the network output approaches the optimal dispatch and the multiplier approaches the system marginal price. Forward and backward propagation are implemented by hand, with no deep-learning framework.

## 📂 Repository Contents

| Folder | Language | Contents |
|---|---|---|
| 🧮 [`pdl_numpy/`](pdl_numpy) | Python | Primal-dual learning for ED on a 3-generator toy system and the IEEE 30-bus system |
| 📐 [`reference_solution_matpower/`](reference_solution_matpower) | MATLAB | Reference ED solutions (dispatch and marginal price) used to check the learned solution |

## 🏷️ File Naming

`<system>_<problem>_<method or variant>.<ext>`

| Part | Values |
|---|---|
| `<system>` | `toy3gen`, `ieee30` |
| `<problem>` | `ed` (economic dispatch) |
| `<method or variant>` | `pdl_single_lambda`, `pdl_dual_network`, `reference_most_pmin`, `reference_most_fuel` |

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

## 📄 License

_To be added._
