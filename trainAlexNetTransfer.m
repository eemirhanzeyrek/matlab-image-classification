clear
clc

dataPath = fullfile(pwd, 'dataSet');
if ~isfolder(dataPath)
    error('Dataset folder not found: %s', dataPath);
end

tdata = imageDatastore(dataPath, 'IncludeSubfolders', true, 'LabelSource', 'foldernames');
numClasses = numel(categories(tdata.Labels));

[trainRatio, valRatio, testRatio] = deal(0.7, 0.15, 0.15);
[trainingData, validationData, testData] = splitEachLabel(tdata, trainRatio, valRatio, testRatio, 'randomized');

baseNet = alexnet;
inputSize = baseNet.Layers(1).InputSize;

augTrain = augmentedImageDatastore(inputSize(1:2), trainingData, 'ColorPreprocessing', 'gray2rgb');
augValidation = augmentedImageDatastore(inputSize(1:2), validationData, 'ColorPreprocessing', 'gray2rgb');
augTest = augmentedImageDatastore(inputSize(1:2), testData, 'ColorPreprocessing', 'gray2rgb');

layers = [
    baseNet.Layers(1:end-3)
    fullyConnectedLayer(numClasses, 'WeightLearnRateFactor', 10, 'BiasLearnRateFactor', 10)
    softmaxLayer
    classificationLayer
];

options = trainingOptions( ...
    'sgdm', ...
    'MiniBatchSize', 32, ...
    'MaxEpochs', 30, ...
    'InitialLearnRate', 0.0001, ...
    'Shuffle', 'every-epoch', ...
    'ValidationData', augValidation, ...
    'ValidationFrequency', 50, ...
    'Verbose', true, ...
    'Plots', 'training-progress' ...
);

net = trainNetwork(augTrain, layers, options);
[Ypred, scores] = classify(net, augTest);
accuracy = mean(Ypred == testData.Labels);
fprintf('Test Accuracy (AlexNet Transfer): %.2f%%\n', accuracy * 100);
confusionchart(testData.Labels, Ypred);
save('alexNetTransferModel.mat', 'net');
