function cancerClassifierApp

    screenSize = get(0, 'ScreenSize');
    windowWidth = 600;
    windowHeight = 400;
    windowPosition = [(screenSize(3) - windowWidth) / 2, (screenSize(4) - windowHeight) / 2, windowWidth, windowHeight];

    hFig = figure('Position', windowPosition, 'Name', 'Model Selection and Result Display', 'NumberTitle', 'off', 'MenuBar', 'none', 'ToolBar', 'none', 'Resize', 'off');  

    hButtonGroup = uibuttongroup('Parent', hFig, 'Position', [0.02, 0.1, 0.3, 0.8]);

    hRadiobutton1 = uicontrol(hButtonGroup, 'Style', 'radiobutton', 'String', 'Custom CNN', ...
                              'Position', [10, 200, 150, 30], 'Value', 1);
    
    hRadiobutton2 = uicontrol(hButtonGroup, 'Style', 'radiobutton', 'String', 'AlexNet Transfer', ...
                              'Position', [10, 170, 150, 30]);

    hButton = uicontrol('Parent', hFig, 'Style', 'pushbutton', 'String', 'Select Image', ...
                       'Position', [44, 60, 120, 30], 'Callback', @selectImage);
                     
    hAxes = axes('Parent', hFig, 'Position', [0.4, 0.1, 0.55, 0.8]);

    netCustomCnn = [];
    netAlexNetTransfer = [];

    try
        loadedData = load('customCnnModel.mat', 'net');
        netCustomCnn = loadedData.net;
    catch ME
        warning('Custom CNN model could not be loaded: %s', ME.message);
        set(hRadiobutton1, 'Enable', 'off', 'Value', 0);
    end

    try
        loadedData = load('alexNetTransferModel.mat', 'net');
        netAlexNetTransfer = loadedData.net;
    catch ME
        warning('AlexNet Transfer model could not be loaded: %s', ME.message);
        set(hRadiobutton2, 'Enable', 'off', 'Value', 0);
    end

    if isempty(netCustomCnn) && isempty(netAlexNetTransfer)
        close(hFig);
        error('No valid trained models could be loaded. Train a model first.');
    elseif isempty(netCustomCnn)
        set(hRadiobutton2, 'Value', 1);
    end

    function selectImage(~, ~)
        [fileName, filePath] = uigetfile({'*.png;*.jpg;*.jpeg;*.gif', 'Supported File Types'; '*.*', 'All Files'}, 'Select Image File');

        if isequal(fileName, 0)
            disp('The transaction was canceled.');
            return;
        end
        
        imagePath = fullfile(filePath, fileName);
        rawImg = imread(imagePath);

        if get(hRadiobutton1, 'Value') && ~isempty(netCustomCnn)
            selectedNet = netCustomCnn;
        elseif get(hRadiobutton2, 'Value') && ~isempty(netAlexNetTransfer)
            selectedNet = netAlexNetTransfer;
        else
            disp('Invalid model selection.');
            return;
        end

        inputImg = prepareInputImage(rawImg, selectedNet.Layers(1).InputSize);
        [out, scores] = classify(selectedNet, inputImg);
        confidence = max(scores) * 100;

        imshow(rawImg, 'Parent', hAxes);
        title(hAxes, sprintf('%s (%.1f%%)', string(out), confidence));
    end
end

function img = prepareInputImage(rawImg, inputSize)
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
end
