# Classification App with MATLAB
The classification application allows trained deep learning models to classify input images using a custom Convolutional Neural Network (CNN) or transfer learning with AlexNet.

## Description
- Built with **MATLAB** and the Deep Learning Toolbox.
- Supports training a custom CNN (`trainCustomCnn.m`), fine-tuning AlexNet (`trainAlexNetTransfer.m`), batch image preprocessing (`preprocessImageBatch.m`), single-image inference (`predictSingleImage.m`), and interactive classification via GUI (`cancerClassifierApp.m`).

## Project Structure
- `trainCustomCnn.m` — Trains a custom CNN on `dataSet` and saves the trained model as `customCnnModel.mat`.
- `trainAlexNetTransfer.m` — Fine-tunes AlexNet on `dataSet` and saves the model as `alexNetTransferModel.mat`.
- `preprocessImageBatch.m` — Converts batch images to grayscale and resizes them to `227x227`.
- `predictSingleImage.m` — Selects a single image file and runs classification using `net` in the workspace.
- `cancerClassifierApp.m` — Launches a GUI to switch between `Custom CNN` and `AlexNet Transfer` models and display predictions.
- `customCnnModel.mat` — Saved network weights for the custom CNN model.
- `alexNetTransferModel.mat` — Saved network weights for the AlexNet transfer learning model.

## License
ClassificationAppWithMATLAB is available under the MIT license. See the [LICENSE](LICENSE) file for more info.

## Authors
- [@eemirhanzeyrek](https://github.com/eemirhanzeyrek)
