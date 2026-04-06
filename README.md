# Flink Crime Hotspot Project Rewrite

The project is for CS651 Final Project

## Project structure

All scripts are under src/

## Recommended workflow

From the project root:

```bash
python src/preprocess.py \
  --download \
  --year 2024 \
  --per-month-limit 100000 \
  --late-fraction 0.15 \
  --max-delay-minutes 180
python src/experiments.py --input data/crimes_replay_ooo.csv
python src/visualize.py
```

## Single-run examples

Run one Flink configuration manually:

```bash
python src/flink_pipeline.py \
  --input data/crimes_replay_ooo.csv \
  --output results/win6h_wm30_dist \
  --window-hours 6 \
  --watermark-minutes 30 \
  --spatial-col district
```

Verify one result manually:

```bash
python src/verify.py \
  --flink-output results/win6h_wm30_dist \
  --input data/crimes_replay_ooo.csv \
  --window-hours 6 \
  --spatial-col district \
  --save-details-csv results/win6h_wm30_dist_verify.csv \
  --save-metrics-json results/win6h_wm30_dist_verify.json
```
