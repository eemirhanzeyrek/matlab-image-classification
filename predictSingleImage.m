[fileName, filePath] = uigetfile({'*.png;*.jpg;*.jpeg;*.gif', 'Supported File Types'; '*.*', 'All Files'}, 'Select Image File');

if isequal(fileName, 0)
    disp('The transaction was canceled.');
    return;
end

imagePath = fullfile(filePath, fileName);
img = imread(imagePath);
img = imresize(img, [227, 227]);

[out, score] = classify(net, img);

figure;
imshow(img);
title(string(out));
