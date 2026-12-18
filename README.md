# NeuroVision AI

**MRI-Based Brain Tumor Segmentation and Visualization Platform**

NeuroVision AI is a local research interface for the existing PyTorch U-Net brain MRI segmentation project in this repository. It keeps the original model and training notebook and adds an image-upload workspace, segmentation visualizations, optional ground-truth metrics, and downloadable results.

> **Research demonstration only.** This software is not a clinically validated diagnostic device. It must not be used to diagnose cancer or guide patient care. Model probability is not clinical confidence.

## Project architecture cv

```text
front/
  api.py                    Flask application, checkpoint lifecycle and upload/results routes
  model.py                  Original U-Net plus shared preprocessing, inference and metrics
  requirements.txt          Web application and notebook dependencies
  templates/index.html      NeuroVision AI research workspace
  static/css/neurovision.css
  static/js/neurovision.js
  static/                    Existing sample MRI images and original static assets
training module/
  mri-unet.ipynb             Original PyTorch training and evaluation notebook
  README.md                  Original notebook notes and credits
```

The notebook defines the source training workflow and the model architecture. The original Flask file contained a copy of the U-Net; the architecture now lives in `front/model.py` and is shared by the interface. The unrelated `front/create_folds.py` script references a melanoma dataset and is not part of MRI training or inference.

## Model, data and preprocessing

The U-Net has five encoder blocks (3, 64, 128, 256, 512, 1024 channels), four transpose-convolution decoder stages with skip connections, batch normalization, and a one-channel sigmoid output.

| Property | Existing implementation |
|---|---|
| Input | RGB image, resized to 256 × 256, converted to tensor in [0, 1] |
| Output | One-channel 256 × 256 sigmoid probability map |
| Binary mask threshold | 0.5 |
| Training data | Paired MRI and masks from the Kaggle LGG MRI Segmentation dataset |
| Training augmentation | Random horizontal flip applied to image and mask together |
| Optimizer / learning rate | Adam / 0.0001 |
| Batch sizes | 8 for training and validation; 1 for test |
| Training schedule | Up to 100 epochs; notebook early-stopping logic after epoch 50 |
| Loss | Smoothed Dice loss |

Supported uploads are JPEG, PNG and TIFF. Source images are resized to the model's existing 256 × 256 input size; no permanent upload files are created. An optional ground-truth mask must have the same source dimensions as the MRI. Evaluation uses nearest-neighbor resizing for the target mask and reports Dice, IoU, precision, recall and pixel confusion counts only when that mask is supplied.

The probability heatmap represents model output values, not calibrated confidence. No clinical validation or performance claim is made by this interface. The original README reported a Dice score of 0.85; this number is not independently verified by the current application and is therefore not presented as a validated result.

## Install

Use Python 3.10 or later in a virtual environment. From the repository root:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r front\requirements.txt
```

PyTorch and torchvision wheels vary by operating system and CUDA version. If you need a specific GPU build, install the matching PyTorch/torchvision pair using the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) before installing the remaining requirements.

## Run locally

The repository does not include trained weights. Obtain the original project checkpoint `unet54.pt` from the project owner/training run and place it at `front\unet54.pt`, or set `NEUROVISION_WEIGHTS` to its path. The app deliberately does not train a model or substitute random weights.

```powershell
$env:NEUROVISION_WEIGHTS = "C:\path\to\unet54.pt" # optional if stored in front\
python front\api.py
```

Open [http://127.0.0.1:12000](http://127.0.0.1:12000). The app runs CPU inference, as did the original Flask application. If weights are missing or cannot be loaded, the interface explains that setup issue rather than presenting a fabricated prediction.

`NEUROVISION_SECRET_KEY` may be set to a stable random secret if deploying beyond local research use. The application stores no uploaded images on disk; result artifacts are kept temporarily in a bounded in-memory cache for up to 30 minutes, are marked `no-store` for browser caching, and are cleared when the process exits.

## Google Colab

The existing notebook is a Jupyter notebook and can be opened in Google Colab. Upload `training module/mri-unet.ipynb` and make the dataset available in the runtime. Before running its data-loading cell, change the notebook's Windows-only `mask_files` glob to the dataset path in Colab (for example, `/content/kaggle_3m/*/*_mask*`) and update `PATH` to a writable checkpoint path such as `/content/unet54.pt`. The notebook then retains its original model and training pipeline; training is optional and is not needed when an existing checkpoint is available.

To try the web interface in Colab, install the listed dependencies, make the checkpoint available as `/content/front/unet54.pt`, then launch `python front/api.py` and use Colab's port forwarding/tunnel feature for port `12000`. Do not expose identifiable patient data through a public tunnel.

## Original research provenance and customization

The original project describes a PyTorch U-Net for lower-grade glioma segmentation. The training notebook credits the U-Net paper, the Kaggle dataset and an initial-visualization notebook adapted from a Keras U-Net example. See [training module/README.md](training%20module/README.md) for its original credits. No licence file was present in the supplied repository; no new licence is asserted here. Check with the original project authors before redistribution.

**NeuroVision AI customization work:** local Flask research interface, responsive visual design, shared inference module, upload validation, ephemeral in-memory result downloads, mask overlays and probability visualization, optional ground-truth metrics, and updated documentation. This interface work does not claim authorship of the original model, training method, weights, dataset, or reported research results.

## Screenshots

![NeuroVision AI research workspace. This capture shows the checkpoint-unavailable state because no trained weights are included in this repository.](front/neurovision-dashboard.png)

The screenshot documents the interface, not a model prediction. Run the application with an available checkpoint and sample MRI image to see the live results view.
