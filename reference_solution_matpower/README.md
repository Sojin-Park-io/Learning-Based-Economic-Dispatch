# 📐 Reference ED Solutions (MATPOWER / MOST)

[← Back to repository overview](../README.md)

MATLAB script that solves the economic dispatch of the IEEE 30-bus system with MATPOWER/MOST and exports the result to Excel. The exported files are the ground truth against which the learned dispatch and marginal price in [`../pdl_numpy`](../pdl_numpy) are compared.

## 📜 Script

| Script | What it does | Output |
|---|---|---|
| `ieee30_ed_reference_most_pmin.m` | Sets linear generation costs, a non-zero minimum output for the first three generators, and total load of 510.2 MW; solves with MOST and exports dispatch, limits, cost coefficients and the multipliers of the generator limits. | `Input_case_ieee30_min.xlsx`, `Output_case_ieee30_min.xlsx` |

Copy the two output files to `../pdl_numpy/data/` to use them in the Python scripts.

## 🛠️ Requirements

MATLAB, MATPOWER with MOST, Gurobi (`most.solver = 'GUROBI'`; another MOST-supported solver can be substituted).
