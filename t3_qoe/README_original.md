# T3 · QoE score (explainable formula, no ML)

Owner: T3 lead. Folder layout:

- src/          scripts, run in order (01_..., 02_..., ...)
- data/         per-customer indicator tables built from Data/lot_teams (never leaves the workspace)
- out/          diagnostics and intermediate scores
- submissions/  every file sent to the leaderboard, never overwritten: t3_vNN_<label>.csv
- notes/        formula, weights, why, and the leaderboard score of each version (notes/scores.md)

Python: ~/.venvs/odc-hackathon/bin/python
