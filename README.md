# EDITOR: An Evolutionary Dynamic Optimization Framework for Parallel Text-to-Image Restoration

## 1. Requirements
* **CUDA:** 12.4
* **Python:** 3.12

---

## 2. Installation Guide

Follow these steps to set up the environment from scratch:

### Step 1: Clone the Core Framework
```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
```
```bash
cd custom_nodes
git clone https://github.com/Comfy-Org/ComfyUI-Manager.git
cd ..
```
### Step 2. Environment Configuration 
It is highly recommended to use a Conda virtual environment to manage dependencies and avoid library conflicts:

```bash
conda create -n EDITOR python=3.12 -y
conda activate EDITOR
conda install pip -y
pip install -r requirements.txt
```

### Step 3. Model Weights & Configuration
Download the required model weights and place them in the specified directories.

#### A. Text Encoders
Visit the [HuggingFace - SD 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/tree/main/text_encoders) repository and download:
* `clip_g.safetensors`
* `clip_l.safetensors`
* `t5xxl_fp8_e4m3fn.safetensors` (**Note: Rename this file to `t5xxl.safetensors`**)

> **Target Directory**: `ComfyUI/models/clip/`

#### B. Checkpoints
Visit [HuggingFace - SD 3.5 Medium](https://huggingface.co/stabilityai/stable-diffusion-3.5-medium/blob/main/sd3.5_medium.safetensors) and download:
* `sd3.5_medium.safetensors`

> **Target Directory**: `ComfyUI/models/checkpoints/`

#### C. ROI model
Visit [Google Drive](https://drive.google.com/file/d/1-jKfmpyGtJ0UAgEQ23zylRsmQ82qigzB/view) and download:
* `rahf_model.pt`

> **Target Directory**: `evolution/`
---

## How to Run

After the base environment is ready, move the research-specific files into the `ComfyUI` root directory:

1. Transfer the following components into the `ComfyUI/` root:
    * `evolution/` folder
    * `run.py`
2. Run the evolutionary optimization using the following command:
```bash

python run.py
```

## Parameters

| Argument        | Type   | Description |
|----------------|--------|------------|
| `--prompt`     | string | Text prompt used to guide image generation |
| `--H`          | int    | Output image height (in pixels) |
| `--W`          | int    | Output image width (in pixels) |
| `--seed`       | int    | the seed (for reproducible sampling) |
| `--outdir`       | string  | dir to write results to |
| `--save_interval` | int | Frequency of saving intermediate images (0 to disable) |

## Results

| Stable Diffusion 3.5 | Our EDITOR Method |
| :---: | :---: |
| <img src="assets/SD_bridge.png" width="100%"> | <img src="assets/EDITOR_bridge.png" width="100%"> |
| <img src="assets/SD_man.png" width="100%"> | <img src="assets/EDITOR_man.png" width="100%"> |
| <img src="assets/SD_bus.png" width="100%"> | <img src="assets/EDITOR_bus.png" width="100%"> |