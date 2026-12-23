# Source model artifacts

This directory records the original YOLO11n model files used as the source for model conversion and export. The binary model files are not tracked; their expected hashes are listed in `MANIFEST.sha256`.

## Model specification

- YOLO11n with three detection scales (P3/P4/P5), strides 8/16/32, and three classes (`R_mask`, `W_mask`, `N_mask`)
- Input: `images`, static `float32 [1, 3, 640, 640]`
- Output: `output0`, `float32 [1, 7, 8400]`
- ONNX opset 17
- 2,582,737 parameters; 6.4 GFLOPs

## Artifact notes

The original ONNX and PyTorch exports agree within the recorded floating-point tolerance on the fixed verification inputs. A separate one-epoch smoke-run export did not match the reference model and is not the source used for deployment.

## Verify available files

```bash
cd artifacts/source
# Linux / macOS / Git Bash
sha256sum -c MANIFEST.sha256
# Windows PowerShell, from the repository root
python check_onnx.py --model artifacts/source/best_fp32.onnx --pt artifacts/source/best.pt
```

## Why model binaries are not tracked

The repository ignores `*.onnx` and `*.pt` to avoid storing model binaries in Git. Use the manifest to verify separately obtained files.
