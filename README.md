# Classification App with MATLAB

![MATLAB Image Classification](banner.jpg)

The classification application allows trained deep learning models to classify input images using a custom Convolutional Neural Network (CNN) or transfer learning with AlexNet.

## Features
- **Dual Model Support:** Train and compare a lightweight custom CNN from scratch against a fine-tuned AlexNet transfer learning model.
- **Automated Preprocessing:** Automatically resizes inputs to `227×227` and adapts color channels (grayscale / RGB) to match the active model's input layer.
- **Interactive Desktop GUI:** Switch between trained models, select images via file dialog, and view predicted class labels with confidence scores (`%`).
- **Evaluation & Visualization:** Stratified `70% / 15% / 15%` train/validation/test split, live training progress plots, test accuracy reporting, and confusion matrices.

## Requirements
- **MATLAB**
- **Deep Learning Toolbox**
- **Image Processing Toolbox**
- **Deep Learning Toolbox Model for AlexNet Network** *(for `trainAlexNetTransfer.m`)*

## Models Overview

| Model | Input Size | Architecture | Optimizer | Epochs | Split (Train / Val / Test) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Custom CNN** (`trainCustomCnn.m`) | `227×227×1` (Grayscale) | 3× (`Conv2D` → `BatchNorm` → `ReLU` → `MaxPool`) → `FC` → `Softmax` | `adam` (`lr = 1e-4`) | 10 | 70% / 15% / 15% |
| **AlexNet Transfer** (`trainAlexNetTransfer.m`) | `227×227×3` (RGB / Auto-converted) | Pretrained `alexnet` feature extractor + fine-tuned `FC` → `Softmax` | `sgdm` (`lr = 1e-4`) | 30 | 70% / 15% / 15% |

## Dataset Structure
Place your labeled images inside a `dataSet/` directory in the project root, organized into one subfolder per class (folder names are used automatically as class labels):

```text
dataSet/
├── class_1/
│   ├── img001.jpg
│   └── ...
├── class_2/
│   └── ...
└── class_3/
    └── ...
```

## Usage

### 1. Train Models
Run either training script from the project root in MATLAB:
```matlab
trainCustomCnn          % Saves customCnnModel.mat
trainAlexNetTransfer    % Saves alexNetTransferModel.mat
```

### 2. Launch the Interactive GUI
```matlab
cancerClassifierApp
```
Select **Custom CNN** or **AlexNet Transfer**, click **Select Image**, and view the predicted class and confidence percentage.

### 3. Run Single-Image Inference
Load a trained model into the MATLAB workspace and run:
```matlab
load('alexNetTransferModel.mat', 'net')
predictSingleImage
```

## Project Structure
- `trainCustomCnn.m` — Trains the custom CNN on `dataSet/` and saves weights to `customCnnModel.mat`.
- `trainAlexNetTransfer.m` — Fine-tunes AlexNet on `dataSet/` and saves weights to `alexNetTransferModel.mat`.
- `preprocessImageBatch.m` — Batch processing function (for MATLAB `imageBatchProcessor`) that converts RGB images to grayscale and resizes them to `227×227`.
- `predictSingleImage.m` — Classifies a single user-selected image using the `net` variable in the workspace.
- `cancerClassifierApp.m` — Desktop GUI to switch between models and display predictions with confidence scores.
- `customCnnModel.mat` — Saved network weights for the custom CNN model.
- `alexNetTransferModel.mat` — Saved network weights for the AlexNet transfer learning model.
- `banner.jpg` — Project cover banner.

## License
This project is available under the MIT License. See the [LICENSE](LICENSE) file for more info.

## Author
- [@eemirhanzeyrek](https://github.com/eemirhanzeyrek)
