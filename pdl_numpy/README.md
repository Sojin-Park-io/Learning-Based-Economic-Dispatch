# 🧮 Primal-Dual Learning for Economic Dispatch (NumPy)

[← Back to repository overview](../README.md)

## 🧠 Method

For demand `D`, a fully connected network with sigmoid activations outputs the generator dispatch `P`. The output layer is scaled as

```
P = sigmoid(z) * (Pmax - Pmin) + Pmin
```

so generator limits hold by construction. Training minimizes the Lagrangian

```
L(theta, lambda) = sum_i cost_i(P_i) + lambda * (D - sum_i P_i)
```

with two alternating updates per epoch:

- `theta ← theta − alpha_theta · ∂L/∂theta` (backpropagation, implemented by hand)
- `lambda ← lambda − alpha_lambda · (sum_i P_i − D)`

At convergence `lambda` approaches the system marginal price and `P` approaches the optimal dispatch.

## 📜 Scripts

| Script | System | What it does |
|---|---|---|
| `toy3gen_ed_pdl_single_lambda.py` | 3 generators, `D` = 1400 MW, linear costs | Self-contained demonstration. Parameters and the known optimum are defined in the script. |
| `ieee30_ed_pdl_single_lambda.py` | IEEE 30-bus (6 generators) | Final version. Network `[1, 512, 128, 4, 6]`, 10 000 epochs. Reports MAE, MSE and MAPE against the reference dispatch, the error of `lambda`, and training time. |
| `ieee30_ed_pdl_dual_network.py` | IEEE 30-bus | Extension in which `lambda` is predicted by a second (dual) network instead of being a scalar, with demand sampled from a truncated normal distribution. |

Each script plots the convergence of the dispatch, of `lambda`, and of the power-balance error.

## 🗂️ Data

`data/` holds reference solutions produced by the MATLAB scripts in [`../reference_solution_matpower`](../reference_solution_matpower).

| File | Columns |
|---|---|
| `Input_case_ieee30_*.xlsx` | bus load, bus marginal price |
| `Output_case_ieee30_*.xlsx` | optimal `Pg`, `Pmax`, `Pmin`, cost coefficients, and for `_min` the multipliers of the generator limits |

`_min` is used by `ieee30_ed_pdl_single_lambda.py` and `_fuel` by `ieee30_ed_pdl_dual_network.py`.

## ▶️ How to run

Run from this folder, because the data paths are relative (`data/...`).

```bash
python toy3gen_ed_pdl_single_lambda.py
python ieee30_ed_pdl_single_lambda.py
python ieee30_ed_pdl_dual_network.py
```

## 🛠️ Requirements

Python 3, `numpy`, `pandas`, `openpyxl`, `matplotlib`, `scikit-learn`, `scipy`.
