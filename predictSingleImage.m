if ~exist('net', 'var')
    error('No trained model "net" found in the workspace. Load a .mat model first.');
end

[fileName, filePath] = uigetfile({'*.png;*.jpg;*.jpeg;*.gif', 'Supported File Types'; '*.*', 'All Files'}, 'Select Image File');

if isequal(fileName, 0)
    disp('The transaction was canceled.');
    return;
end

imagePath = fullfile(filePath, fileName);
rawImg = imread(imagePath);

inputSize = net.Layers(1).InputSize;
img = imresize(rawImg, inputSize(1:2));

expectedChannels = 1;
if numel(inputSize) >= 3
    expectedChannels = inputSize(3);
end

if expectedChannels == 1 && size(img, 3) == 3
    img = rgb2gray(img);
elseif expectedChannels == 3 && size(img, 3) == 1
    img = cat(3, img, img, img);
end

[out, score] = classify(net, img);
confidence = max(score) * 100;

figure;
imshow(rawImg);
title(sprintf('%s (%.1f%%)', string(out), confidence));
