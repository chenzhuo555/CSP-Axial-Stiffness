#Parameter Recommendation for Axial Stiffness of Corrugated Steel Plates

This repository provides a graphical user interface (GUI) for machine-learning-assisted parameter recommendation of corrugated steel plates based on a trained CatBoost regression model. The program maps a target axial stiffness to feasible geometric parameter combinations and ranks candidate designs according to prediction error and material usage.


-Load a trained CatBoost model and the axial-stiffness database.

-Input a target axial stiffness and allowable tolerance.

-Optionally fix any subset of the design parameters l, n, t, and h.

-Generate candidate parameter combinations within the database ranges.

-Predict axial stiffness for each candidate using CatBoost.

-Calculate steel volume and mass.

-Report minimum-material solutions, best solutions by corrugation type, minimum-error solutions, and feasible Pareto solutions.
