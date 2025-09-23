%% 高速列车轴承智能故障诊断 - 问题3求解
% 基于模型融合的迁移诊断方法
clear;
clc;
close all;
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 设置随机种子，确保结果可重复
rng(42);

%% 参数设置
% 数据路径和结果保存路径
resultDir = './问题3结果/';
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end
 % 北辰single独家开发，转载请注明出处
% 创建图像保存目录
figDir = fullfile(resultDir, '图像/');
if ~exist(figDir, 'dir')
    mkdir(figDir);
end

% 置信度阈值
confidenceThreshold = 0.7; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 类别标签映射
classLabels = {'正常', '内圈故障', '外圈故障', '滚动体故障'};
classLabelsEng = {'N', 'IR', 'OR', 'B'};

% 可视化颜色设置
colors = [0, 0.4470, 0.7410;   % 蓝色 - 正常 % B站北辰single原创开发，侵权必究
          0.8500, 0.3250, 0.0980;   % 橙色 - 内圈故障
          0.9290, 0.6940, 0.1250;   % 黄色 - 外圈故障
          0.4940, 0.1840, 0.5560];  % 紫色 - 滚动体故障
          
% 目标域文件列表
targetFiles = {'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', ...
               'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P'};
 % 北辰single独家开发，转载请注明出处
%% 加载源域特征数据
fprintf('加载问题1特征数据...\n');
try
    load('./问题1结果/问题1_特征数据.mat', 'featureData');
    fprintf('成功加载源域特征数据\n');
catch
    error('无法加载问题1_特征数据.mat文件，请确保文件存在且格式正确');
end % 北辰single独家开发，转载请注明出处

% 获取源域数据
sourceFeatures = featureData.features;
sourceNormalizedFeatures = featureData.normalizedFeatures;
sourceLabels = featureData.labels;
sourceSelectedFeatures = featureData.selectedFeatures;
selectedFeatureIndices = featureData.selectedFeatureIndices;

% 显示源域数据信息 % B站北辰single原创开发，侵权必究
fprintf('源域数据信息：\n');
fprintf('  特征数量: %d\n', size(sourceFeatures, 2));
fprintf('  选择的特征数量: %d\n', size(sourceSelectedFeatures, 2));
fprintf('  样本数量: %d\n', size(sourceFeatures, 1));
fprintf('  类别分布: \n');
tabulate(sourceLabels);

%% 加载目标域特征数据 % B站北辰single原创开发，侵权必究
fprintf('加载问题3目标域特征数据...\n');
try
    load('./问题3结果/问题3_目标域特征数据.mat', 'targetFeatureData');
    fprintf('成功加载目标域特征数据\n');
catch
    error('无法加载问题3_目标域特征数据.mat文件，请确保文件存在且格式正确');
end

% 获取目标域数据 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
targetFeatures = targetFeatureData.features;
targetNormalizedFeatures = targetFeatureData.normalizedFeatures;
targetSelectedFeatures = targetFeatureData.selectedFeatures;
targetFileNames = targetFeatureData.fileNames;

% 显示目标域数据信息
fprintf('目标域数据信息：\n');
fprintf('  特征数量: %d\n', size(targetFeatures, 2));
fprintf('  选择的特征数量: %d\n', size(targetSelectedFeatures, 2)); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
fprintf('  样本数量: %d\n', size(targetFeatures, 1));

% 统计每个文件的样本数量
uniqueFiles = unique(targetFileNames);
fprintf('每个文件的样本数量：\n');
fileCounts = zeros(length(uniqueFiles), 1);
for i = 1:length(uniqueFiles)
    fileCounts(i) = sum(strcmp(targetFileNames, uniqueFiles{i})); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    fprintf('  %s: %d个样本\n', uniqueFiles{i}, fileCounts(i));
end

%% 加载预训练模型
fprintf('加载问题2预训练模型...\n');
try
    load('./问题2结果/问题2_训练模型.mat', 'trainedModels');
    fprintf('成功加载预训练模型\n');
catch % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    error('无法加载问题2_训练模型.mat文件，请确保文件存在且格式正确');
end

% 获取模型
svmModel = trainedModels.SVM;
rfModel = trainedModels.RF;
knnModel = trainedModels.KNN;
adaboostModel = trainedModels.AdaBoost;
stackingModel = trainedModels.MetaModel; % B站北辰single原创开发，侵权必究
metaModel = trainedModels.MetaModel;  % 获取Stacking的元模型

% 定义基础模型列表（不包括Stacking）
baseModels = {svmModel, rfModel, knnModel, adaboostModel};
baseModelNames = {'SVM', '随机森林', 'KNN', 'AdaBoost'};
 % 北辰single独家开发，转载请注明出处
% 定义要使用的所有模型列表（包括Stacking）
modelNames = {'SVM', '随机森林', 'KNN', 'AdaBoost', 'Stacking'};
modelWeights = [trainedModels.SVMAccuracy,trainedModels.RFAccuracy,trainedModels.KNNAccuracy,trainedModels.AdaBoostAccuracy,trainedModels.StackingAccuracy];  % 使用模型在测试集上的准确率作为权重

% 归一化权重
modelWeights = modelWeights / sum(modelWeights);
 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
fprintf('模型权重：\n');
for i = 1:length(modelNames)
    fprintf('  %s: %.4f\n', modelNames{i}, modelWeights(i));
end

%% 特征规范化和迁移预处理
fprintf('开始特征规范化和迁移预处理...\n');

% 使用问题1中选择的特征子集
sourceSelectedFeatures = sourceNormalizedFeatures(:, selectedFeatureIndices); % 代码作者:北辰single，B站同名
targetSelectedFeatures = targetNormalizedFeatures(:, selectedFeatureIndices);

fprintf('特征选择完成，使用%d个特征\n', size(sourceSelectedFeatures, 2));

%% 模型预测
fprintf('开始模型预测...\n');

% 初始化预测结果矩阵
numTargetSamples = size(targetSelectedFeatures, 1); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
numClasses = 4;  % 四类故障
allPredictions = zeros(numTargetSamples, numClasses, length(modelNames));

% 使用基础模型进行预测
baseModelScores = cell(length(baseModels), 1);
for i = 1:length(baseModels)
    fprintf('使用%s模型预测...\n', baseModelNames{i});
    
    currentModel = baseModels{i}; % B站北辰single原创开发，侵权必究
    
    % 对于SVM模型，需要特殊处理概率输出
    if i == 1  % SVM模型
        [~, score] = predict(currentModel, targetSelectedFeatures);
        % 标准化分数使其和为1
        baseModelScores{i} = score ./ sum(score, 2);
        allPredictions(:,:,i) = baseModelScores{i};
    else  % 其他基础模型
        [~, score] = predict(currentModel, targetSelectedFeatures);
        baseModelScores{i} = score; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        allPredictions(:,:,i) = baseModelScores{i};
    end
end

% 对Stacking模型进行特殊处理
fprintf('使用Stacking集成模型预测...\n');
% 构建元特征
metaFeatures = [baseModelScores{1}, baseModelScores{2}, baseModelScores{3}, baseModelScores{4}];
% 使用元模型进行预测 % B站北辰single原创开发，侵权必究
[~, stackingScore] = predict(metaModel, metaFeatures);
allPredictions(:,:,5) = stackingScore;  % 5是Stacking模型的索引

% 模型融合 - 加权平均
weightedPredictions = zeros(numTargetSamples, numClasses);
for i = 1:length(modelNames)
    weightedPredictions = weightedPredictions + allPredictions(:,:,i) * modelWeights(i);
end
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 找出每个样本最可能的类别和置信度
[predictionConfidence, finalPredictions] = max(weightedPredictions, [], 2);

% 将预测结果转换为类别标签
predictedLabels = cell(numTargetSamples, 1);
for i = 1:numTargetSamples % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    predictedLabels{i} = classLabelsEng{finalPredictions(i)};
    
    % 如果置信度低于阈值，标记为"不确定"
    if predictionConfidence(i) < confidenceThreshold
        predictedLabels{i} = [predictedLabels{i}, '?'];
    end
end

% 统计每个类别的样本数量
fprintf('预测结果类别分布：\n'); % B站北辰single原创开发，侵权必究
tabulate(finalPredictions);

%% 可视化预测结果
fprintf('开始可视化预测结果...\n');

% 1. 每个文件的预测类别分布
fileLabels = cell(length(uniqueFiles), 1);
fileDistributions = zeros(length(uniqueFiles), numClasses);
 % 代码作者:北辰single，B站同名
for i = 1:length(uniqueFiles)
    fileIndices = strcmp(targetFileNames, uniqueFiles{i});
    filePredictions = finalPredictions(fileIndices);
    fileConfidence = predictionConfidence(fileIndices);
    
    % 计算每个类别的比例
    for j = 1:numClasses
        fileDistributions(i, j) = sum(filePredictions == j) / sum(fileIndices);
    end % 版权所有:B站北辰single，请勿抄袭盗用
    
    % 判断该文件的主要类别
    [maxProb, maxClass] = max(fileDistributions(i, :));
    fileLabels{i} = classLabelsEng{maxClass};
    
    % 如果最大比例低于阈值，标记为"不确定"
    if maxProb < 0.7 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        fileLabels{i} = [fileLabels{i}, '?'];
    end
end

% 显示每个文件的预测结果
fprintf('每个文件的预测类别：\n');
for i = 1:length(uniqueFiles)
    fprintf('  %s: %s (%.2f%% 置信度)\n', uniqueFiles{i}, fileLabels{i}, max(fileDistributions(i, :))*100); % B站北辰single原创开发，侵权必究
end

% 绘制每个文件的类别分布柱状图
figure('Position', [100, 100, 1200, 800]);
bar(fileDistributions, 'stacked');
xlabel('文件', 'FontSize', 12); % B站北辰single原创开发，侵权必究
ylabel('类别比例', 'FontSize', 12);
title('目标域每个文件的故障类型预测分布', 'FontSize', 14);
legend(classLabels, 'Location', 'northeast');
xticks(1:length(uniqueFiles));
xticklabels(uniqueFiles);
grid on;
saveas(gcf, fullfile(figDir, '问题3_文件类别分布.png'));
print(fullfile(figDir, '问题3_文件类别分布'), '-dpng', '-r300');
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 2. 预测置信度分布
figure('Position', [100, 100, 800, 600]);
histogram(predictionConfidence, 20, 'Normalization', 'probability');
hold on;
line([confidenceThreshold, confidenceThreshold], [0, 0.3], 'Color', 'r', 'LineStyle', '--', 'LineWidth', 2);
text(confidenceThreshold+0.02, 0.25, ['阈值: ', num2str(confidenceThreshold)], 'Color', 'r', 'FontSize', 12); % B站北辰single原创开发，侵权必究
xlabel('预测置信度', 'FontSize', 12);
ylabel('频率', 'FontSize', 12);
title('目标域样本预测置信度分布', 'FontSize', 14);
grid on;
saveas(gcf, fullfile(figDir, '问题3_预测置信度分布.png'));
print(fullfile(figDir, '问题3_预测置信度分布'), '-dpng', '-r300');
 % 北辰single独家开发，转载请注明出处
% 3. 使用t-SNE可视化特征分布
fprintf('使用t-SNE进行特征可视化...\n');
% 合并源域和目标域数据以便统一t-SNE映射
combinedFeatures = [sourceSelectedFeatures; targetSelectedFeatures];
combinedLabels = [sourceLabels; finalPredictions];
combinedDomains = [ones(size(sourceLabels)); 2*ones(size(finalPredictions))];  % 1表示源域，2表示目标域

% 执行t-SNE降维
tsneOptions = statset('MaxIter', 100); % B站北辰single原创开发，侵权必究
Y = tsne(combinedFeatures, 'Algorithm', 'exact', 'Distance', 'euclidean', 'NumDimensions', 2, 'Options', tsneOptions, 'Perplexity', 30);

% 分离源域和目标域的t-SNE结果
Ysource = Y(combinedDomains == 1, :);
Ytarget = Y(combinedDomains == 2, :);
sourceLabelsForPlot = sourceLabels; % 北辰single独家开发，转载请注明出处
targetLabelsForPlot = finalPredictions;

% 绘制t-SNE可视化图（源域和目标域分开）
figure('Position', [100, 100, 1200, 600]);

% 源域
subplot(1, 2, 1);
gscatter(Ysource(:,1), Ysource(:,2), sourceLabelsForPlot, colors, 'o', 8);
title('源域数据t-SNE可视化', 'FontSize', 14);
xlabel('t-SNE维度1', 'FontSize', 12); % B站北辰single原创开发，侵权必究
ylabel('t-SNE维度2', 'FontSize', 12);
legend(classLabels, 'Location', 'best');
grid on;

% 目标域
subplot(1, 2, 2); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
gscatter(Ytarget(:,1), Ytarget(:,2), targetLabelsForPlot, colors, 'o', 8);
title('目标域数据t-SNE可视化（预测标签）', 'FontSize', 14);
xlabel('t-SNE维度1', 'FontSize', 12);
ylabel('t-SNE维度2', 'FontSize', 12);
legend(classLabels, 'Location', 'best');
grid on;

saveas(gcf, fullfile(figDir, '问题3_tSNE可视化_源域与目标域.png'));
print(fullfile(figDir, '问题3_tSNE可视化_源域与目标域'), '-dpng', '-r300');
%% % 北辰single独家开发，转载请注明出处
% 绘制t-SNE可视化图（所有数据，区分域）
figure('Position', [100, 100, 800, 600]);
domainMarkers = {'o', 'x'};  % 源域使用圆圈，目标域使用叉号
domainNames = {'源域', '目标域'};

% 为每个类别和域绘制散点图 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
hold on;
for i = 1:numClasses
    for j = 1:2  % 1表示源域，2表示目标域
        indices = combinedLabels == i & combinedDomains == j;
        scatter(Y(indices, 1), Y(indices, 2), 50, colors(i,:), domainMarkers{j}, 'LineWidth', 1.5);
    end
end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
hold on;

title('源域和目标域数据t-SNE联合可视化', 'FontSize', 14);
xlabel('t-SNE维度1', 'FontSize', 12);
ylabel('t-SNE维度2', 'FontSize', 12);

% 创建自定义图例
h1 = zeros(numClasses, 1);
h2 = zeros(2, 1); % 代码作者:北辰single，B站同名
for i = 1:numClasses
    h1(i) = plot(NaN, NaN, 'o', 'Color', colors(i,:), 'MarkerSize', 8, 'LineWidth', 1.5);
end
for i = 1:2
    h2(i) = plot(NaN, NaN, domainMarkers{i}, 'Color', 'k', 'MarkerSize', 8, 'LineWidth', 1.5);
end
% legend([h1; h2], [classLabels, domainNames], 'Location', 'best');
grid on;

saveas(gcf, fullfile(figDir, '问题3_tSNE可视化_联合.png')); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
print(fullfile(figDir, '问题3_tSNE可视化_联合'), '-dpng', '-r300');

% 4. 计算每个模型的预测
modelPredictions = zeros(numTargetSamples, length(modelNames));
for i = 1:length(baseModels)
    [~, modelPredictions(:,i)] = max(allPredictions(:,:,i), [], 2);
end
% 对Stacking单独处理
[~, modelPredictions(:,5)] = max(allPredictions(:,:,5), [], 2);
 % B站北辰single原创开发，侵权必究
% 计算每个样本的预测一致性（有多少比例的模型给出相同预测）
predictionConsistency = zeros(numTargetSamples, 1);
for i = 1:numTargetSamples
    % 统计出现最多的预测类别的比例
    counts = histcounts(modelPredictions(i,:), 1:numClasses+1);
    predictionConsistency(i) = max(counts) / length(modelNames);
end % B站北辰single原创开发，侵权必究

figure('Position', [100, 100, 800, 600]);
histogram(predictionConsistency, 10, 'Normalization', 'probability');
xlabel('预测一致性', 'FontSize', 12);
ylabel('频率', 'FontSize', 12);
title('目标域样本预测一致性分布', 'FontSize', 14);
grid on;
saveas(gcf, fullfile(figDir, '问题3_预测一致性分布.png'));
print(fullfile(figDir, '问题3_预测一致性分布'), '-dpng', '-r300');
 % 代码作者:北辰single，B站同名
% 5. 模型预测一致性热图
figure('Position', [100, 100, 800, 600]);
confusionMat = zeros(length(modelNames), length(modelNames));
for i = 1:length(modelNames)
    for j = 1:length(modelNames)
        % 计算两个模型预测相同的样本比例 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        confusionMat(i, j) = sum(modelPredictions(:,i) == modelPredictions(:,j)) / numTargetSamples;
    end
end

heatmap(modelNames, modelNames, confusionMat, 'ColorbarVisible', 'on', ...
    'CellLabelColor','none', 'FontSize', 12); % B站北辰single原创开发，侵权必究
title('模型预测一致性热图');

saveas(gcf, fullfile(figDir, '问题3_模型一致性热图.png'));
print(fullfile(figDir, '问题3_模型一致性热图'), '-dpng', '-r300');

% 6. 每个文件的预测标签饼图
figure('Position', [100, 100, 1200, 800]);
numRows = 4;
numCols = 4;
for i = 1:length(uniqueFiles) % 代码作者:北辰single，B站同名
    subplot(numRows, numCols, i);
    fileIndices = strcmp(targetFileNames, uniqueFiles{i});
    filePredictions = finalPredictions(fileIndices);
    
    % 计算每个类别的数量
    classCounts = zeros(numClasses, 1);
    for j = 1:numClasses % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        classCounts(j) = sum(filePredictions == j);
    end
    
    % 绘制饼图
    if sum(classCounts) > 0
        pie(classCounts); % 北辰single独家开发，转载请注明出处
    else
        pie([1,0,0,0]); % 如果没有样本，绘制一个空饼图
    end
    
    title([uniqueFiles{i}, ' (', fileLabels{i}, ')'], 'FontSize', 10);
    
    % 添加图例（仅在第一个子图中）
    if i == 1
        legend(classLabels, 'Location', 'southoutside', 'Orientation', 'horizontal');
    end % B站北辰single原创开发，侵权必究
end

saveas(gcf, fullfile(figDir, '问题3_文件预测饼图.png'));
print(fullfile(figDir, '问题3_文件预测饼图'), '-dpng', '-r300');

%% 保存预测结果
fprintf('保存预测结果...\n');

% 创建结果表格
resultTable = table(); % 代码作者:北辰single，B站同名
resultTable.FileName = targetFileNames';
resultTable.PredictedLabel = finalPredictions;
resultTable.PredictedLabelText = predictedLabels;
resultTable.Confidence = predictionConfidence;
resultTable.Consistency = predictionConsistency;
 % 版权所有:B站北辰single，请勿抄袭盗用
% 添加每个模型的预测
for i = 1:length(modelNames)
    resultTable.([modelNames{i}, 'Prediction']) = modelPredictions(:,i);
end

% 保存详细预测结果
writetable(resultTable, fullfile(resultDir, '问题3_预测结果详细.xlsx'));

% 创建每个文件的汇总结果表格 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
fileResultTable = table();
fileResultTable.FileName = uniqueFiles';
fileResultTable.PredictedLabel = fileLabels;
fileResultTable.SampleCount = fileCounts;

% 添加每个类别的比例
for i = 1:numClasses
    fileResultTable.([classLabelsEng{i}, 'Ratio']) = fileDistributions(:,i);
end % B站北辰single原创开发，侵权必究

% 保存文件汇总结果
writetable(fileResultTable, fullfile(resultDir, '问题3_文件预测结果.xlsx'));

fprintf('问题3求解完成！结果已保存至%s目录\n', resultDir);

%% 输出最终的目标域文件标签预测结果 % 北辰single独家开发，转载请注明出处
fprintf('\n目标域文件的最终标签预测结果：\n');
fprintf('----------------------------------\n');
fprintf('文件名\t预测标签\t置信度\n');
fprintf('----------------------------------\n');
for i = 1:length(uniqueFiles)
    fprintf('%s\t%s\t\t%.2f%%\n', uniqueFiles{i}, fileLabels{i}, max(fileDistributions(i, :))*100);
end
fprintf('----------------------------------\n');