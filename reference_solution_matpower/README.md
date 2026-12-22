# 📐 Reference ED Solutions (MATPOWER / MOST)

[← Back to repository overview](../README.md)

MATLAB scripts that solve the economic dispatch of the IEEE 30-bus system with MATPOWER/MOST and export the result to Excel. The exported files are the ground truth against which the learned dispatch and marginal price in [`../pdl_numpy`](../pdl_numpy) are compared.

## 📜 Scripts

| Script | What it does | Output |
|---|---|---|
| `ieee30_ed_reference_most_pmin.m` | Sets linear generation costs, a non-zero minimum output for the first three generators, and total load of 509 MW; solves with MOST and exports dispatch, limits, cost coefficients and the multipliers of the generator limits. | `Input_case_ieee30_min.xlsx`, `Output_case_ieee30_min.xlsx` |
| `ieee30_ed_reference_most_fuel.m` | Sets linear generation costs and removes line-flow limits (no-network case); solves with MOST. | `Input_case_ieee30_fuel.xlsx`, `Output_case_ieee30_fuel.xlsx` |

Copy the output files to `../pdl_numpy/data/` to use them in the Python scripts.

## 🛠️ Requirements

MATLAB, MATPOWER with MOST, Gurobi (`most.solver = 'GUROBI'`; another MOST-supported solver can be substituted).
