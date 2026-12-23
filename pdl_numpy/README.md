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
| `ieee30_ed_pdl_single_lambda.py` | IEEE 30-bus (6 generators) | Final version. Network `[1, 512, 128, 4, 6]`, 10 000 epochs. Computes MAE, MSE and MAPE against the reference dispatch and the error of `lambda` (stored in the `perform_*` variables), and prints the training time. |

Each script plots the convergence of the dispatch, of `lambda`, and of the power-balance error.

## 🗂️ Data

`data/` holds reference solutions produced by the MATLAB scripts in [`../reference_solution_matpower`](../reference_solution_matpower).

| File | Rows | Columns (no header row) |
|---|---|---|
| `Input_case_ieee30_min.xlsx` | 30 buses | bus load [MW], bus marginal price [$/MWh] |
| `Output_case_ieee30_min.xlsx` | 6 generators | optimal `Pg`, `Pmax`, `Pmin`, cost coefficients `c2`, `c1`, `c0`, multiplier of the upper limit, multiplier of the lower limit |

`Input` is what the problem is given (the load) plus the price to reproduce; `Output` is the answer the network should reach (the optimal dispatch) plus the generator data needed to build the problem.

The `_min` case used here sets a minimum generation of 20 MW on generators 1–3 and scales the total load to 510.2 MW. Its marginal price is 20 $/MWh, set by generator 1.

## ▶️ How to run

Run from this folder, because the data paths are relative (`data/...`).

```bash
python toy3gen_ed_pdl_single_lambda.py
python ieee30_ed_pdl_single_lambda.py
```

## 🛠️ Requirements

Python 3, `numpy`, `pandas`, `openpyxl`, `matplotlib`, `scikit-learn`, `scipy`.
