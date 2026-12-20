# Rebuild the seed summaries

In this directory run `python3 rebuild.py --output reproduced` with a new output directory. The script uses Python's standard library. Its input `run_rows.json` lists the source result SHA-256, grouping fields and per-run metric values. Each source-filtered or official VisDrone record includes a run identifier for lookup within its combined source JSON.

AP is on a 0–100 scale. Each historical configuration has three seeds. The video-derived AOD-4 study crosses three partition seeds with two training seeds. The SD is the descriptive sample standard deviation across the three or six runs. The original solo configurations retain their client IDs and report own-client AP. Empty cells indicate inapplicable metrics. Cumulative model-state payload uses decimal MB.

The five CSVs cover 32 historical AOD-4 configurations, four source-filtered methods, eight VisDrone condition-method pairs under official scoring, four paired FedProx comparisons, and fourteen video-derived AOD-4 condition/study/method groups. The representative replay is reported separately in `representative_comparison.csv`.
