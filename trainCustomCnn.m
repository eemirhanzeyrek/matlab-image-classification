clear
clc

dataPath = fullfile(pwd, 'dataSet');
if ~isfolder(dataPath)
    error('Dataset folder not found: %s', dataPath);
end

imds = imageDatastore(dataPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
numClasses = numel(categories(imds.Labels));

[imdsTrain, imdsValidation, imdsTest] = splitEachLabel(imds, 0.7, 0.15, 0.15, 'randomized');

inputSize = [227 227 1];
augTrain = augmentedImageDatastore(inputSize(1:2), imdsTrain, 'ColorPreprocessing', 'rgb2gray');
augValidation = augmentedImageDatastore(inputSize(1:2), imdsValidation, 'ColorPreprocessing', 'rgb2gray');
augTest = augmentedImageDatastore(inputSize(1:2), imdsTest, 'ColorPreprocessing', 'rgb2gray');

layers = [
    imageInputLayer(inputSize, "Name", "imageinput")

    convolution2dLayer([3 3], 8, "Name", "conv_1", "Padding", "same")
    batchNormalizationLayer("Name", "bn_1")
    reluLayer("Name", "relu_1")
    maxPooling2dLayer([2 2], "Name", "maxpool_1", "Stride", [2 2])

    convolution2dLayer([3 3], 16, "Name", "conv_2", "Padding", "same")
    batchNormalizationLayer("Name", "bn_2")
    reluLayer("Name", "relu_2")
    maxPooling2dLayer([2 2], "Name", "maxpool_2", "Stride", [2 2])

    convolution2dLayer([3 3], 32, "Name", "conv_3", "Padding", "same")
    batchNormalizationLayer("Name", "bn_3")
    reluLayer("Name", "relu_3")
    maxPooling2dLayer([2 2], "Name", "maxpool_3", "Stride", [2 2])

    fullyConnectedLayer(numClasses, "Name", "fc")
    softmaxLayer("Name", "softmax")
    classificationLayer("Name", "classoutput")
];

options = trainingOptions('adam', ...
    'MiniBatchSize', 32, ...
    'MaxEpochs', 10, ...
    'InitialLearnRate', 0.0001, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augValidation, ...
    'ValidationFrequency', 50, ...
    'Verbose', true, ...
    'Plots', 'training-progress');

net = trainNetwork(augTrain, layers, options);
[Ypred, scores] = classify(net, augTest);
accuracy = mean(Ypred == imdsTest.Labels);
fprintf('Test Accuracy (Custom CNN): %.2f%%\n', accuracy * 100);
confusionchart(imdsTest.Labels, Ypred);
save('customCnnModel.mat', 'net');
