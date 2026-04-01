# Exporting YOLOX models to ONNX

This document explains how to export YOLOX models from this repository to the ONNX format using the included CLI helpers.


## Exporting with the bundled CLI

This repository provides two scripts for exporting models to ONNX:

- __Regular Pre-trained YOLOX Models__, `yolox/cli/export_onnx.py`: export pretrained models by name.
- __Custom YOLOX Models__, `yolox/cli/export_onnx_custom.py`: export custom single-class models from a weights file (ie for targeted person tracking with OC-Sort or Bytetrack trackers).

Common flags supported by both scripts include:

- `-n/--name`: model name (for `export_onnx.py`) or identifier/weights path usage (see `export_onnx_custom.py`).
- `--onnx-name`: output ONNX filename (required).
- `-o/--opset`: ONNX opset version (default 11).
- `--batch-size`: batch size (default 1).
- `--dynamic`: make the input batch dimension dynamic.
- `--onnxsim`: simplify the ONNX graph after export.
- `--half`: convert model to FP16 after export.
- `--keep-io`: keep input/output tensors as FP32 when using `--half`.

And, for custom YOLOX models using `export_onnx_custom.py`,
- `--weights-path`: path to model weights for custom YOLOX model to export.
- `--yolox-size`: YOLOX model size specified in weights_path; `small`, `tiny` or `large`


### Example: export a pretrained model

To export a "small" size YOLOX model to ONNX, with 16-bit precision and opset 12
```bash
uv run python yolox/cli/export_onnx.py --name yolox_s --onnx-name yolox_s_16_o12_exported.onnx --dynamic --half --keep-io --opset 12
```

### Example: export a custom single-class model

To export a "small" size custom, single-class YOLOX model to ONNX
(as used in the OC-Sort tracker system), with 16-bit precision and opset 12
```bash
uv run python yolox/cli/export_onnx_custom.py --name yolox_s --onnx-name yolox_s_custom_16_o12_exported.onnx \
    --dynamic --half --keep-io --opset 12 --weights-path path\to\custom\yolox\weights.pth --yolox-size small
```

__Note:__ the custom YOLOX weights used in the OC-Sort system can be found [here](https://github.com/emirhanbayar/Fast-Deep-OC-SORT)



