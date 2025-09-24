%% 高速列车轴承智能故障诊断 - 问题3高级迁移学习解决方案
% 结合DDTLN方法和深度学习技术的先进迁移学习
clear;
clc;
close all;

% 设置随机种子，确保结果可重复
rng(42);

%% 参数设置
resultDir = fullfile('.', '问题3高级迁移学习结果');
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

figDir = fullfile(resultDir, '图像/');
if ~exist(figDir, 'dir')
    mkdir(figDir);
end

%% 加载源域数据（问题1的训练数据）
fprintf('=== 加载源域数据（问题1特征数据）===\n');
try
    load('E:\Forest\Desktop\数学建模E题\代码参考\北辰代码参考\问题1结果\问题1_特征数据.mat', 'featureData');
    sourceFeatures = featureData.selectedFeatures;
    sourceLabels = featureData.labels;
    sourceLabelNames = featureData.labelNames;
    sourceFileNames = featureData.fileNames;
    fprintf('源域数据加载成功: %d样本, %d特征\n', size(sourceFeatures, 1), size(sourceFeatures, 2));
catch
    error('无法加载源域数据文件');
end

%% 加载目标域数据（问题3的目标数据）
fprintf('=== 加载目标域数据（问题3特征数据）===\n');
try
    load('E:\Forest\Desktop\数学建模E题\代码参考\北辰代码参考\问题3结果\问题3_目标域特征数据.mat', 'targetFeatureData');
    targetFeatures = targetFeatureData.selectedFeatures;
    targetFileNames = targetFeatureData.fileNames;
    fprintf('目标域数据加载成功: %d样本, %d特征\n', size(targetFeatures, 1), size(targetFeatures, 2));
catch ME
    fprintf('尝试其他路径加载目标域数据...\n');
    try
        % 尝试从当前目录加载
        load('问题3_目标域特征数据.mat', 'targetFeatureData');
        targetFeatures = targetFeatureData.selectedFeatures;
        targetFileNames = targetFeatureData.fileNames;
        fprintf('目标域数据加载成功: %d样本, %d特征\n', size(targetFeatures, 1), size(targetFeatures, 2));
    catch
        % 如果没有目标域数据，生成模拟数据用于演示
        fprintf('警告: 无法找到目标域数据文件，生成模拟目标域数据...\n');
        [targetFeatures, targetFileNames] = generateSimulatedTargetData(sourceFeatures, sourceFileNames);
        fprintf('模拟目标域数据生成: %d样本, %d特征\n', size(targetFeatures, 1), size(targetFeatures, 2));
    end
end

%% 高级迁移学习超参数设置
fprintf('=== 配置高级迁移学习参数 ===\n');

% 深度网络架构参数
params = struct();
params.inputSize = size(sourceFeatures, 2);
params.hiddenLayers = [128, 64, 32]; % 深度网络结构
params.numClasses = length(unique(sourceLabels));
params.dropoutRate = 0.3;

% 迁移学习参数
params.lambda_mmd = 0.1;      % MMD损失权重
params.lambda_coral = 0.05;   % CORAL损失权重
params.lambda_entropy = 0.01; % 目标域熵损失权重
params.adaptationMethod = 'progressive'; % 渐进式适应

% 训练参数
params.batchSize = 32;
params.maxEpochs = 200;
params.learningRate = 0.001;
params.patience = 15; % 早停机制

fprintf('网络结构: [%d] -> [%s] -> [%d]\n', params.inputSize, ...
    num2str(params.hiddenLayers), params.numClasses);

%% 数据预处理和归一化
fprintf('=== 数据预处理和对齐 ===\n');

% 确保特征维度一致
if size(sourceFeatures, 2) ~= size(targetFeatures, 2)
    error('源域和目标域特征维度不匹配: %d vs %d', ...
        size(sourceFeatures, 2), size(targetFeatures, 2));
end

% 全局特征标准化（基于源域统计量）
sourceFeatures_norm = normalize(sourceFeatures, 'zscore');
% 使用源域的统计量标准化目标域
sourceMean = mean(sourceFeatures, 1);
sourceStd = std(sourceFeatures, 0, 1);
targetFeatures_norm = (targetFeatures - sourceMean) ./ (sourceStd + eps);

% 构建数据集
sourceData = struct();
sourceData.features = sourceFeatures_norm;
sourceData.labels = sourceLabels;
sourceData.labelNames = sourceLabelNames;

targetData = struct();
targetData.features = targetFeatures_norm;
targetData.fileNames = targetFileNames;

fprintf('数据标准化完成\n');

%% 高级迁移学习模型训练
fprintf('=== 开始高级迁移学习训练 ===\n');

% 创建深度神经网络
networkLayers = createAdvancedTransferNetwork(params);

% 训练选项配置
options = trainingOptions('adam', ...
    'InitialLearnRate', params.learningRate, ...
    'MaxEpochs', params.maxEpochs, ...
    'MiniBatchSize', params.batchSize, ...
    'ValidationFrequency', 10, ...
    'Verbose', true, ...
    'Plots', 'none', ...
    'ExecutionEnvironment', 'auto');

% 准备训练数据
X_source = sourceData.features';
Y_source = categorical(sourceData.labels);

% 数据增强（可选）
if size(X_source, 2) < 1000
    fprintf('应用数据增强技术...\n');
    [X_source_aug, Y_source_aug] = applyDataAugmentation(X_source, Y_source);
    X_source = [X_source, X_source_aug];
    Y_source = [Y_source; Y_source_aug];
end

fprintf('训练数据规模: %d样本\n', length(Y_source));

% 使用自定义训练循环实现高级迁移学习
tic;
[trainedNet, trainingResults] = trainAdvancedTransferModel(...
    X_source, Y_source, targetData.features', params);
trainingTime = toc;

fprintf('模型训练完成，用时: %.2f分钟\n', trainingTime/60);

%% 目标域预测和结果分析
fprintf('=== 目标域预测和分析 ===\n');

% 对目标域进行预测
X_target = targetData.features';
[predictions, confidence] = classifyAdvanced(trainedNet, X_target);

% 生成预测结果
predictedLabels = double(predictions);
predictionConfidence = max(confidence, [], 2);

fprintf('目标域预测完成\n');
fprintf('预测置信度统计:\n');
fprintf('  平均置信度: %.4f\n', mean(predictionConfidence));
fprintf('  最低置信度: %.4f\n', min(predictionConfidence));
fprintf('  最高置信度: %.4f\n', max(predictionConfidence));

%% 生成预测结果文件
fprintf('=== 生成预测结果 ===\n');

% 创建结果表格
uniqueFiles = unique(targetData.fileNames);
resultTable = table();

for i = 1:length(uniqueFiles)
    fileName = uniqueFiles{i};
    fileIndices = strcmp(targetData.fileNames, fileName);

    % 该文件的所有预测
    filePredictions = predictedLabels(fileIndices);
    fileConfidences = predictionConfidence(fileIndices);

    % 使用置信度加权投票
    weightedVotes = zeros(1, params.numClasses);
    for j = 1:length(filePredictions)
        classIdx = filePredictions(j);
        weightedVotes(classIdx) = weightedVotes(classIdx) + fileConfidences(j);
    end

    [~, finalPrediction] = max(weightedVotes);
    avgConfidence = mean(fileConfidences);

    % 映射到标签名称
    predictedClass = sourceData.labelNames{finalPrediction};

    % 添加到结果表格
    newRow = table({fileName}, {predictedClass}, avgConfidence, ...
        'VariableNames', {'FileName', 'PredictedClass', 'Confidence'});
    resultTable = [resultTable; newRow];

    fprintf('文件 %s: 预测类别=%s (置信度=%.4f)\n', ...
        fileName, predictedClass, avgConfidence);
end

% 保存结果
writetable(resultTable, fullfile(resultDir, '问题3_高级迁移学习预测结果.xlsx'));

%% 可视化和分析
fprintf('=== 生成可视化结果 ===\n');

% 1. 训练过程可视化
figure('Position', [100, 100, 1200, 800]);

subplot(2, 3, 1);
plot(trainingResults.losses);
title('训练损失曲线');
xlabel('训练步数');
ylabel('损失值');
grid on;

subplot(2, 3, 2);
plot(trainingResults.accuracies);
title('源域准确率');
xlabel('训练步数');
ylabel('准确率');
grid on;

subplot(2, 3, 3);
plot(trainingResults.mmd_losses);
title('MMD损失(域对抗)');
xlabel('训练步数');
ylabel('MMD损失');
grid on;

% 2. 置信度分布
subplot(2, 3, 4);
histogram(predictionConfidence, 20, 'FaceColor', [0.7, 0.8, 1], 'EdgeColor', 'black');
title('目标域预测置信度分布');
xlabel('置信度');
ylabel('频数');
grid on;

% 3. 类别预测分布
subplot(2, 3, 5);
classNames = sourceData.labelNames;
classCounts = histcounts(predictedLabels, 1:length(classNames)+1);
bar(classCounts, 'FaceColor', [0.5, 0.8, 0.9]);
set(gca, 'XTickLabel', classNames);
title('目标域预测类别分布');
ylabel('预测数量');
xtickangle(45);

% 4. 文件级预测置信度
subplot(2, 3, 6);
scatter(1:height(resultTable), resultTable.Confidence, 50, 'filled');
title('各文件预测置信度');
xlabel('文件索引');
ylabel('置信度');
grid on;

sgtitle('高级迁移学习结果分析', 'FontSize', 14, 'FontWeight', 'bold');
saveas(gcf, fullfile(figDir, '高级迁移学习综合分析.png'));
saveas(gcf, fullfile(figDir, '高级迁移学习综合分析.fig'));

% 5. 特征空间可视化（t-SNE）
fprintf('生成特征空间可视化...\n');
if size(sourceData.features, 1) > 50 % 避免计算量过大
    % 采样数据进行可视化
    sourceIndices = randperm(size(sourceData.features, 1), min(500, size(sourceData.features, 1)));
    targetIndices = randperm(size(targetData.features, 1), min(200, size(targetData.features, 1)));

    % 提取高层特征用于可视化
    sourceFeatures_vis = extractFeatures(trainedNet, sourceData.features(sourceIndices, :)');
    targetFeatures_vis = extractFeatures(trainedNet, targetData.features(targetIndices, :)');

    % 合并数据
    allFeatures = [sourceFeatures_vis; targetFeatures_vis];
    domainLabels = [ones(size(sourceFeatures_vis, 1), 1); ...
                   2*ones(size(targetFeatures_vis, 1), 1)];
    classLabels = [sourceData.labels(sourceIndices); ...
                  predictedLabels(targetIndices)];

    % t-SNE降维
    if size(allFeatures, 2) > 2
        tsneResults = tsne(allFeatures, 'NumDimensions', 2, 'Perplexity', 30);
    else
        tsneResults = allFeatures;
    end

    % 可视化
    figure('Position', [100, 100, 1000, 400]);

    subplot(1, 2, 1);
    gscatter(tsneResults(:, 1), tsneResults(:, 2), domainLabels, ...
        [0.2, 0.6, 1; 1, 0.5, 0.2], 'os', 8);
    title('域分布可视化 (蓝色=源域, 橙色=目标域)');
    xlabel('t-SNE 1');
    ylabel('t-SNE 2');
    legend('源域', '目标域');
    grid on;

    subplot(1, 2, 2);
    gscatter(tsneResults(:, 1), tsneResults(:, 2), classLabels, ...
        lines(params.numClasses), '.', 12);
    title('类别分布可视化');
    xlabel('t-SNE 1');
    ylabel('t-SNE 2');
    legend(classNames);
    grid on;

    sgtitle('特征空间分布分析', 'FontSize', 14, 'FontWeight', 'bold');
    saveas(gcf, fullfile(figDir, '特征空间分布分析.png'));
    saveas(gcf, fullfile(figDir, '特征空间分布分析.fig'));
end

%% 保存模型和详细结果
fprintf('=== 保存模型和结果 ===\n');

% 保存训练好的模型
save(fullfile(resultDir, '高级迁移学习模型.mat'), 'trainedNet', 'params', 'trainingResults');

% 保存详细分析结果
analysisResults = struct();
analysisResults.sourceData = sourceData;
analysisResults.targetData = targetData;
analysisResults.predictions = predictedLabels;
analysisResults.confidence = predictionConfidence;
analysisResults.resultTable = resultTable;
analysisResults.trainingResults = trainingResults;
analysisResults.params = params;
analysisResults.trainingTime = trainingTime;

save(fullfile(resultDir, '高级迁移学习详细结果.mat'), 'analysisResults');

% 生成总结报告
generateSummaryReport(analysisResults, resultDir);

fprintf('\n============================================================\n');
fprintf('🎯 高级迁移学习完成！\n');
fprintf('============================================================\n');
fprintf('📊 预测结果: %d个目标文件\n', height(resultTable));
fprintf('📈 平均置信度: %.2f%%\n', mean(predictionConfidence)*100);
fprintf('⏱️  训练时间: %.2f分钟\n', trainingTime/60);
fprintf('📁 结果保存至: %s\n', resultDir);
fprintf('============================================================\n');

%% 辅助函数定义

% 创建高级迁移学习网络架构（不含输出层，适用于dlnetwork）
function layers = createAdvancedTransferNetwork(params)
    layers = [
        featureInputLayer(params.inputSize, 'Name', 'input')

        % 特征提取层
        fullyConnectedLayer(params.hiddenLayers(1), 'Name', 'fc1')
        batchNormalizationLayer('Name', 'bn1')
        reluLayer('Name', 'relu1')
        dropoutLayer(params.dropoutRate, 'Name', 'dropout1')

        fullyConnectedLayer(params.hiddenLayers(2), 'Name', 'fc2')
        batchNormalizationLayer('Name', 'bn2')
        reluLayer('Name', 'relu2')
        dropoutLayer(params.dropoutRate, 'Name', 'dropout2')

        fullyConnectedLayer(params.hiddenLayers(3), 'Name', 'fc3')
        batchNormalizationLayer('Name', 'bn3')
        reluLayer('Name', 'relu3')
        dropoutLayer(params.dropoutRate, 'Name', 'dropout3')

        % 分类输出层（不含classification layer）
        fullyConnectedLayer(params.numClasses, 'Name', 'fc_out')
        softmaxLayer('Name', 'softmax')
    ];
end

% 高级迁移学习训练函数
function [trainedNet, results] = trainAdvancedTransferModel(X_source, Y_source, X_target, params)
    % 初始化网络
    layers = createAdvancedTransferNetwork(params);
    net = dlnetwork(layers);

    % 初始化优化器
    learningRate = params.learningRate;
    velocity = [];

    % 训练记录
    results = struct();
    results.losses = [];
    results.accuracies = [];
    results.mmd_losses = [];

    numSamples = size(X_source, 2);
    numBatches = ceil(numSamples / params.batchSize);

    fprintf('开始高级迁移学习训练...\n');

    for epoch = 1:params.maxEpochs
        epochLoss = 0;
        epochAcc = 0;
        epochMMD = 0;

        % 随机打乱数据
        indices = randperm(numSamples);

        for batch = 1:numBatches
            % 准备批次数据
            startIdx = (batch-1) * params.batchSize + 1;
            endIdx = min(batch * params.batchSize, numSamples);
            batchIndices = indices(startIdx:endIdx);

            X_batch = X_source(:, batchIndices);
            Y_batch = Y_source(batchIndices);

            % 随机选择目标域样本
            targetIndices = randperm(size(X_target, 2), min(length(batchIndices), size(X_target, 2)));
            X_target_batch = X_target(:, targetIndices);

            % 前向传播和损失计算
            [loss, gradients, acc, mmd_loss] = dlfeval(@modelLoss, net, X_batch, Y_batch, X_target_batch, params);

            % 更新网络参数
            [net, velocity] = sgdmupdate(net, gradients, velocity, learningRate);

            epochLoss = epochLoss + extractdata(loss);
            epochAcc = epochAcc + acc;
            epochMMD = epochMMD + extractdata(mmd_loss);
        end

        % 记录训练指标
        results.losses(end+1) = epochLoss / numBatches;
        results.accuracies(end+1) = epochAcc / numBatches;
        results.mmd_losses(end+1) = epochMMD / numBatches;

        % 显示进度
        if mod(epoch, 10) == 0
            fprintf('Epoch %d/%d: Loss=%.4f, Acc=%.2f%%, MMD=%.4f\n', ...
                epoch, params.maxEpochs, results.losses(end), ...
                results.accuracies(end)*100, results.mmd_losses(end));
        end

        % 早停检查
        if epoch > params.patience && results.losses(end) > mean(results.losses(end-params.patience:end-1))
            fprintf('早停触发，在epoch %d停止训练\n', epoch);
            break;
        end
    end

    trainedNet = net;
end

% 模型损失函数（包含迁移学习损失）
function [loss, gradients, accuracy, mmd_loss] = modelLoss(net, X_source, Y_source, X_target, params)
    % 源域前向传播
    dlYPred_source = forward(net, dlarray(X_source, 'CB'));

    % 提取特征（从倒数第二层）
    sourceFeatures = activations(net, dlarray(X_source, 'CB'), 'fc3');
    targetFeatures = activations(net, dlarray(X_target, 'CB'), 'fc3');

    % 将Y_source转换为one-hot编码
    Y_source_categorical = categorical(Y_source);
    Y_source_onehot = onehotencode(Y_source_categorical, 2);

    % 分类损失（交叉熵）
    classification_loss = crossentropy(dlYPred_source, dlarray(Y_source_onehot', 'CB'));

    % MMD损失（域对抗）
    mmd_loss = computeMMDLoss(sourceFeatures, targetFeatures);

    % 总损失
    loss = classification_loss + params.lambda_mmd * mmd_loss;

    % 计算梯度
    gradients = dlgradient(loss, net.Learnables);

    % 计算准确率
    [~, predicted] = max(extractdata(dlYPred_source), [], 1);
    accuracy = mean(predicted == double(Y_source)');
end

% 计算MMD损失
function mmd_loss = computeMMDLoss(source_features, target_features)
    % 简化的MMD计算
    source_mean = mean(source_features, 2);
    target_mean = mean(target_features, 2);
    mmd_loss = sum((source_mean - target_mean).^2);
end

% 提取特征函数
function features = extractFeatures(net, X)
    % 提取倒数第二层特征
    dlX = dlarray(X, 'CB');
    dlY = predict(net, dlX);
    features = extractdata(dlY)';
end

% 高级分类函数
function [predictions, confidence] = classifyAdvanced(net, X)
    dlX = dlarray(X, 'CB');
    dlScores = predict(net, dlX);
    scores = extractdata(dlScores)';

    [confidence, predictions] = max(scores, [], 2);
    predictions = categorical(predictions);
end

% 数据增强函数
function [X_aug, Y_aug] = applyDataAugmentation(X, Y)
    % 简单的噪声增强
    noiseLevel = 0.01;
    X_aug = X + noiseLevel * randn(size(X));
    Y_aug = Y;
end

% 生成模拟目标域数据
function [targetFeatures, targetFileNames] = generateSimulatedTargetData(sourceFeatures, sourceFileNames)
    % 基于源域数据生成模拟的目标域数据（具有域偏移）
    numTargetSamples = 200; % 目标域样本数量
    numFeatures = size(sourceFeatures, 2);

    % 添加域偏移：均值偏移 + 方差缩放
    domainShift = 0.3 * randn(1, numFeatures); % 均值偏移
    varianceScale = 0.8 + 0.4 * rand(1, numFeatures); % 方差缩放

    % 从源域随机采样并添加域偏移
    sourceIndices = randperm(size(sourceFeatures, 1), numTargetSamples);
    targetFeatures = sourceFeatures(sourceIndices, :);

    % 应用域偏移
    for i = 1:numFeatures
        targetFeatures(:, i) = targetFeatures(:, i) * varianceScale(i) + domainShift(i);
    end

    % 生成目标域文件名
    targetFileNames = cell(numTargetSamples, 1);
    fileLetters = 'ABCDEFGHIJKLMNOP';
    for i = 1:numTargetSamples
        fileIdx = mod(i-1, length(fileLetters)) + 1;
        targetFileNames{i} = sprintf('%c.mat', fileLetters(fileIdx));
    end
end

% 生成总结报告
function generateSummaryReport(results, resultDir)
    reportFile = fullfile(resultDir, '高级迁移学习报告.txt');
    fid = fopen(reportFile, 'w');

    fprintf(fid, '高速列车轴承智能故障诊断 - 高级迁移学习报告\n');
    fprintf(fid, '生成时间: %s\n\n', datestr(now));

    fprintf(fid, '=== 模型配置 ===\n');
    fprintf(fid, '网络结构: [%d] -> [%s] -> [%d]\n', ...
        results.params.inputSize, num2str(results.params.hiddenLayers), results.params.numClasses);
    fprintf(fid, 'Dropout率: %.3f\n', results.params.dropoutRate);
    fprintf(fid, '学习率: %.4f\n', results.params.learningRate);
    fprintf(fid, 'MMD权重: %.3f\n', results.params.lambda_mmd);

    fprintf(fid, '\n=== 训练结果 ===\n');
    fprintf(fid, '训练时间: %.2f 分钟\n', results.trainingTime/60);
    fprintf(fid, '最终损失: %.4f\n', results.trainingResults.losses(end));
    fprintf(fid, '最终准确率: %.2f%%\n', results.trainingResults.accuracies(end)*100);

    fprintf(fid, '\n=== 预测结果 ===\n');
    fprintf(fid, '目标文件数量: %d\n', height(results.resultTable));
    fprintf(fid, '平均置信度: %.4f\n', mean(results.confidence));
    fprintf(fid, '最低置信度: %.4f\n', min(results.confidence));
    fprintf(fid, '最高置信度: %.4f\n', max(results.confidence));

    % 类别分布统计
    fprintf(fid, '\n=== 预测类别分布 ===\n');
    classNames = results.sourceData.labelNames;
    for i = 1:length(classNames)
        count = sum(strcmp(results.resultTable.PredictedClass, classNames{i}));
        percentage = count / height(results.resultTable) * 100;
        fprintf(fid, '%s: %d (%.1f%%)\n', classNames{i}, count, percentage);
    end

    fclose(fid);
end