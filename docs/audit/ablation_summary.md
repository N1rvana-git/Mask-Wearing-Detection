# Track A ablation summary

_Generated at 2026-12-20T12:04:33+08:00 from `runs/trackA_ablation/*/results.csv`._

| Group | completed epochs | max mAP50 | max mAP50 epoch | max mAP50-95 | max mAP50-95 epoch | last precision | last recall | train time (h) | batch | imgsz | test all mAP50 | test all mAP50-95 | test R_mask mAP50 | test W_mask mAP50 | test W_mask mAP50-95 | test N_mask mAP50 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp0_Baseline | 100 | 0.87226 | 84 | 0.54337 | 84 | 0.86644 | 0.81548 | 5.03553 | 8 | 640 | 0.86937 | 0.47953 | 0.97140 | 0.76200 | 0.41350 | 0.87471 |
| Exp1_WIoU | 100 | 0.83257 | 100 | 0.51526 | 79 | 0.86234 | 0.76521 | 5.60356 | 8 | 640 | 0.87692 | 0.48347 | 0.97408 | 0.77574 | 0.41959 | 0.88094 |
| Exp2_GAM | 100 | 0.83980 | 78 | 0.52597 | 84 | 0.86631 | 0.77703 | 4.57300 | 8 | 640 | 0.87141 | 0.47333 | 0.96719 | 0.77145 | 0.40543 | 0.87560 |
| Exp3_GAM_WIoU | 100 | 0.83542 | 61 | 0.51921 | 61 | 0.85702 | 0.76424 | 4.54536 | 8 | 640 | 0.85652 | 0.46792 | 0.96955 | 0.73176 | 0.40173 | 0.86825 |

Training metrics and time are read from each group's `results.csv`; batch/imgsz from `args.yaml`; test metrics from `val_test.json`; params from the `[run] <group> params=...` training-log line.
WIoU effect    = Exp1_WIoU - Exp0_Baseline : test mAP50-95 Δ=+0.0039, W_mask mAP50 Δ=+0.0137
GAM effect     = Exp2_GAM - Exp0_Baseline : test mAP50-95 Δ=-0.0062, W_mask mAP50 Δ=+0.0095
GAM+WIoU eff   = Exp3_GAM_WIoU - Exp0_Baseline : test mAP50-95 Δ=-0.0116, W_mask mAP50 Δ=-0.0302
params: Exp0=2590425, Exp2=3000505 (GAM +15.8%)
