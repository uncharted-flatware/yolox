# Exporting YOLOX models to ONNX or CoreML Package

This document explains how to export YOLOX models to ONNX or CoreMLPackage formats.

__Note:__ the custom YOLOX weights used in the OC-Sort system can be found [here](https://github.com/emirhanbayar/Fast-Deep-OC-SORT)


## Exporting to ONNX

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
uv run python yolox/cli/export_onnx_custom.py --name yolox_s --onnx-name yolox_s_custom_16_o12_exported.onnx --dynamic --half --keep-io --opset 12 --weights-path path\to\custom\yolox\weights.pth --yolox-size small
```

## Exporting to CoreML Package

This repository includes scripts to export YOLOX models into Apple CoreML Package (`.mlpackage`) format suitable for use with Core ML tools and deployment on Apple devices.

- __Regular Pre-trained YOLOX Models__, `yolox/cli/export_coreml.py`: export pretrained YOLOX models by name.
- __Custom YOLOX Models__, `yolox/cli/export_coreml_custom.py`: export custom single-class YOLOX models from a weights file into a CoreML package.

Common flags supported by the CoreML export scripts:

- `-n/--name`: model name (for `export_coreml.py`) or identifier/weights usage (see `export_coreml_custom.py`).
- `--mlpackage-name`: output CoreML package filename (required).
- `--batch-size`: batch size used during export (default 1); note: if using 'dynamic' flag, this sets the MAX batch-size 
- `--dynamic`: enable dynamic batch dimension in the exported model.
- `--half`: convert model to FP16 where supported.

And, for custom YOLOX models using `export_coreml_custom.py`,
- `--weights-path`: path to model weights for custom YOLOX model to export.
- `--yolox-size`: YOLOX model size indicator for custom exports (`tiny`, `small`, `large`, etc.).

### Example: export a pretrained model to CoreML package

Export a pretrained "small" YOLOX model into CoreML package with dynamic batching and 16-bit precision:
```bash
uv run python yolox/cli/export_coreml.py --name yolox_s --mlpackage-name yolox_s_16.mlpackage --dynamic --half --batch-size 32
```

### Example: export a custom single-class model to CoreML package

Export a custom single-class "small" model (used with OC-Sort or Bytetrack) into a CoreML package, with dynamic batching and 16-bit precision:
```bash
uv run python yolox/cli/export_coreml_custom.py --name yolox_s --mlpackage-name yolox_s_16_ocsort_1class.mlpackage --dynamic --batch-size 32 --half --weights-path path\to\custom\yolox\weights.pth --yolox-size small
```
