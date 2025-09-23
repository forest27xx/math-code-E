%% 高速列车轴承智能故障诊断 - 问题2求解
% 集成学习增强型故障诊断模型实现
clear;
clc; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
close all;

% 设置随机种子，确保结果可重复
rng(42);

%% 参数设置
% 结果保存路径
resultDir = './问题2结果/'; % 代码作者:北辰single，B站同名
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

% 创建图像保存目录
figDir = fullfile(resultDir, '图像/');
if ~exist(figDir, 'dir')
    mkdir(figDir);
end % 北辰single独家开发，转载请注明出处

% 数据集划分参数
trainRatio = 0.8;      % 训练集比例
splitBySample = false; % 是否按样本随机划分(false表示按文件划分)

% 交叉验证参数
numFolds = 5;          % 交叉验证折数
 % 代码作者:北辰single，B站同名
% 集成学习参数 - 直接使用默认参数训练模型
% SVM参数
svmParams = struct('KernelFunction', 'rbf', 'BoxConstraint', 10, 'KernelScale', 'auto');

% 随机森林参数
rfParams = struct('NumTrees', 100, 'MinLeafSize', 1);

% KNN参数
knnParams = struct('NumNeighbors', 5, 'Distance', 'euclidean');
 % B站北辰single原创开发，侵权必究
% AdaBoost参数
adaboostParams = struct('NumLearningCycles', 30, 'LearnRate', 0.1, 'MaxNumSplits', 20);

%% 加载问题1的特征数据
fprintf('加载问题1特征数据...\n');
try
    load('./问题1结果/问题1_特征数据.mat', 'featureData'); % 代码作者:北辰single，B站同名
    fprintf('成功加载特征数据\n');
catch
    error('无法加载问题1_特征数据.mat文件，请确保文件存在且格式正确');
end

% 提取特征和标签
features = featureData.selectedFeatures; % 使用问题1选择的特征
labels = featureData.labels;
labelNames = featureData.labelNames; % 北辰single独家开发，转载请注明出处
fileNames = featureData.fileNames;

fprintf('数据集信息：\n');
fprintf('  特征数量: %d\n', size(features, 2));
fprintf('  样本数量: %d\n', size(features, 1));
fprintf('  类别分布: \n');
tabulate(labelNames);

%% 数据集划分
fprintf('开始数据集划分...\n'); % B站北辰single原创开发，侵权必究

% 获取唯一文件名
uniqueFileNames = unique(fileNames);
fprintf('共有%d个唯一文件\n', length(uniqueFileNames));

% 按类别统计文件
labelCounts = zeros(4, 1); % 四种类别
fileLabels = zeros(length(uniqueFileNames), 1);
 % 北辰single独家开发，转载请注明出处
for i = 1:length(uniqueFileNames)
    % 找到该文件的所有样本
    idx = strcmp(fileNames, uniqueFileNames{i});
    % 获取该文件的标签(应该是相同的)
    fileLabel = labels(find(idx, 1));
    fileLabels(i) = fileLabel;
    % 更新类别计数
    labelCounts(fileLabel + 1) = labelCounts(fileLabel + 1) + 1;
end
 % B站北辰single原创开发，侵权必究


% 初始化为空的cell数组
trainFiles = {};
testFiles = {};
 % 代码作者:北辰single，B站同名
% 按文件划分训练集和测试集
% 对每个类别，按比例选择训练文件和测试文件
for label = 0:3
    fileIdx = find(fileLabels == label);
    numFiles = length(fileIdx);
    numTrainFiles = round(numFiles * trainRatio); % 代码作者:北辰single，B站同名
    
    % 随机打乱
    fileIdx = fileIdx(randperm(numFiles));
    
    % 分配到训练集和测试集
    trainFiles = [trainFiles, uniqueFileNames(fileIdx(1:numTrainFiles))];
    testFiles = [testFiles, uniqueFileNames(fileIdx(numTrainFiles+1:end))]; % 版权所有:B站北辰single，请勿抄袭盗用
end

% 根据文件名找到对应的样本索引
trainIdx = [];
testIdx = [];

for i = 1:length(trainFiles)
    idx = find(strcmp(fileNames, trainFiles{i}));
    trainIdx = [trainIdx, idx]; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
end

for i = 1:length(testFiles)
    idx = find(strcmp(fileNames, testFiles{i}));
    testIdx = [testIdx, idx];
end

% 划分特征和标签
X_train = features(trainIdx, :); % 版权所有:B站北辰single，请勿抄袭盗用
y_train = labels(trainIdx);
X_test = features(testIdx, :);
y_test = labels(testIdx);

fprintf('数据集划分完成：\n');
fprintf('  训练集: %d个样本, %d个文件\n', length(trainIdx), length(trainFiles)); % 版权所有:B站北辰single，请勿抄袭盗用
fprintf('  测试集: %d个样本, %d个文件\n', length(testIdx), length(testFiles));
fprintf('  训练集类别分布: \n');
tabulate(labelNames(trainIdx));
fprintf('  测试集类别分布: \n');
tabulate(labelNames(testIdx));

% 保存数据集划分结果 % 版权所有:B站北辰single，请勿抄袭盗用
trainTestSplit = struct();
trainTestSplit.trainIdx = trainIdx;
trainTestSplit.testIdx = testIdx;
trainTestSplit.trainFiles = trainFiles;
trainTestSplit.testFiles = testFiles;
trainTestSplit.X_train = X_train;
trainTestSplit.y_train = y_train;
trainTestSplit.X_test = X_test;
trainTestSplit.y_test = y_test;
 % 北辰single独家开发，转载请注明出处
save(fullfile(resultDir, '问题2_数据集划分.mat'), 'trainTestSplit');

%% 训练AdaBoost集成模型
fprintf('训练AdaBoost集成模型...\n');

% 创建决策树模板 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
template = templateTree('MaxNumSplits', adaboostParams.MaxNumSplits);

% 训练AdaBoost模型
adaboostModel = fitcensemble(X_train, y_train, ...
                            'Method', 'AdaBoostM2', ...
                            'NumLearningCycles', adaboostParams.NumLearningCycles, ...
                            'Learners', template, ...
                            'LearnRate', adaboostParams.LearnRate, ...
                            'ClassNames', [0; 1; 2; 3]); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 测试集预测
[adaboostPred, adaboostScore] = predict(adaboostModel, X_test);
adaboostAccuracy = sum(adaboostPred == y_test) / length(y_test);
fprintf('AdaBoost测试集准确率: %.4f\n', adaboostAccuracy);

% 计算混淆矩阵
adaboostCM = confusionmat(y_test, adaboostPred);
adaboostCMPercent = 100 * adaboostCM ./ sum(adaboostCM, 2); % 代码作者:北辰single，B站同名

% 计算各类别性能指标
numClasses = size(adaboostCM, 1);
adaboostPrecision = zeros(numClasses, 1);
adaboostRecall = zeros(numClasses, 1);
adaboostF1 = zeros(numClasses, 1);
 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
for c = 1:numClasses
    % Precision = TP / (TP + FP)
    adaboostPrecision(c) = adaboostCM(c, c) / sum(adaboostCM(:, c));
    % Recall = TP / (TP + FN)
    adaboostRecall(c) = adaboostCM(c, c) / sum(adaboostCM(c, :));
    % F1 = 2 * Precision * Recall / (Precision + Recall)
    adaboostF1(c) = 2 * adaboostPrecision(c) * adaboostRecall(c) / (adaboostPrecision(c) + adaboostRecall(c)); % B站北辰single原创开发，侵权必究
end

% 显示AdaBoost性能指标


% 绘制AdaBoost混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(adaboostCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ...
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized'); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
title('AdaBoost模型混淆矩阵');

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_AdaBoost混淆矩阵.png'));
print(fullfile(figDir, '问题2_AdaBoost混淆矩阵.png'), '-dpng', '-r300');

%% 训练SVM模型
fprintf('训练SVM模型...\n');
svmModel = fitcecoc(X_train, y_train, ...
                   'Learners', templateSVM('KernelFunction', svmParams.KernelFunction, ... % 代码作者:北辰single，B站同名
                                         'BoxConstraint', svmParams.BoxConstraint, ...
                                         'KernelScale', svmParams.KernelScale), ...
                   'Coding', 'onevsone');

% 测试集预测
[svmPred, svmScore] = predict(svmModel, X_test); % 代码作者:北辰single，B站同名
svmAccuracy = sum(svmPred == y_test) / length(y_test);
fprintf('SVM测试集准确率: %.4f\n', svmAccuracy);

% 计算混淆矩阵
svmCM = confusionmat(y_test, svmPred);
svmCMPercent = 100 * svmCM ./ sum(svmCM, 2); % 北辰single独家开发，转载请注明出处

% 计算各类别性能指标
numClasses = size(svmCM, 1);
svmPrecision = zeros(numClasses, 1);
svmRecall = zeros(numClasses, 1);
svmF1 = zeros(numClasses, 1); % 北辰single独家开发，转载请注明出处

for c = 1:numClasses
    % Precision = TP / (TP + FP)
    svmPrecision(c) = svmCM(c, c) / sum(svmCM(:, c));
    % Recall = TP / (TP + FN)
    svmRecall(c) = svmCM(c, c) / sum(svmCM(c, :));
    % F1 = 2 * Precision * Recall / (Precision + Recall)
    svmF1(c) = 2 * svmPrecision(c) * svmRecall(c) / (svmPrecision(c) + svmRecall(c));
end
 % B站北辰single原创开发，侵权必究
% 显示SVM性能指标


% 绘制SVM混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(svmCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ... % B站北辰single原创开发，侵权必究
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized');
title('SVM模型混淆矩阵');

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_SVM混淆矩阵.png'));
print(fullfile(figDir, '问题2_SVM混淆矩阵.png'), '-dpng', '-r300'); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

%% 训练随机森林模型
fprintf('训练随机森林模型...\n');
rfModel = fitcensemble(X_train, y_train, ...
                     'Method', 'Bag', ...
                     'NumLearningCycles', rfParams.NumTrees, ...
                     'Learners', templateTree('MinLeafSize', rfParams.MinLeafSize));

% 测试集预测 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
[rfPred, rfScore] = predict(rfModel, X_test);
rfAccuracy = sum(rfPred == y_test) / length(y_test);
fprintf('随机森林测试集准确率: %.4f\n', rfAccuracy);

% 计算混淆矩阵
rfCM = confusionmat(y_test, rfPred);
rfCMPercent = 100 * rfCM ./ sum(rfCM, 2);

% 计算各类别性能指标 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
numClasses = size(rfCM, 1);
rfPrecision = zeros(numClasses, 1);
rfRecall = zeros(numClasses, 1);
rfF1 = zeros(numClasses, 1);

for c = 1:numClasses % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    % Precision = TP / (TP + FP)
    rfPrecision(c) = rfCM(c, c) / sum(rfCM(:, c));
    % Recall = TP / (TP + FN)
    rfRecall(c) = rfCM(c, c) / sum(rfCM(c, :));
    % F1 = 2 * Precision * Recall / (Precision + Recall)
    rfF1(c) = 2 * rfPrecision(c) * rfRecall(c) / (rfPrecision(c) + rfRecall(c));
end % B站北辰single原创开发，侵权必究

% 显示随机森林性能指标


% 绘制随机森林混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(rfCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ...
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized');
title('随机森林模型混淆矩阵'); % 版权所有:B站北辰single，请勿抄袭盗用

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_RF混淆矩阵.png'));
print(fullfile(figDir, '问题2_RF混淆矩阵.png'), '-dpng', '-r300');

% 绘制特征重要性
imp = predictorImportance(rfModel);
[sortedImp, sortedIdx] = sort(imp, 'descend');
 % 北辰single独家开发，转载请注明出处
figure('Position', [100, 100, 800, 600]);
barh(sortedImp(1:min(20, length(sortedImp))));
yticks(1:min(20, length(sortedImp)));
yticklabels(arrayfun(@(x) ['特征 ' num2str(x)], sortedIdx(1:min(20, length(sortedImp))), 'UniformOutput', false));
title('随机森林特征重要性 (前20)', 'FontSize', 14);
xlabel('重要性');
grid on;

% 保存图像 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
saveas(gcf, fullfile(figDir, '问题2_RF特征重要性.png'));
print(fullfile(figDir, '问题2_RF特征重要性.png'), '-dpng', '-r300');

%% 训练KNN模型
fprintf('训练KNN模型...\n');
knnModel = fitcknn(X_train, y_train, ...
                  'NumNeighbors', knnParams.NumNeighbors, ...
                  'Distance', knnParams.Distance, ...
                  'Standardize', true);
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 测试集预测
[knnPred, knnScore] = predict(knnModel, X_test);
knnAccuracy = sum(knnPred == y_test) / length(y_test);
fprintf('KNN测试集准确率: %.4f\n', knnAccuracy);

% 计算混淆矩阵
knnCM = confusionmat(y_test, knnPred);
knnCMPercent = 100 * knnCM ./ sum(knnCM, 2);

% 计算各类别性能指标 % 北辰single独家开发，转载请注明出处
numClasses = size(knnCM, 1);
knnPrecision = zeros(numClasses, 1);
knnRecall = zeros(numClasses, 1);
knnF1 = zeros(numClasses, 1);

for c = 1:numClasses % B站北辰single原创开发，侵权必究
    % Precision = TP / (TP + FP)
    knnPrecision(c) = knnCM(c, c) / sum(knnCM(:, c));
    % Recall = TP / (TP + FN)
    knnRecall(c) = knnCM(c, c) / sum(knnCM(c, :));
    % F1 = 2 * Precision * Recall / (Precision + Recall)
    knnF1(c) = 2 * knnPrecision(c) * knnRecall(c) / (knnPrecision(c) + knnRecall(c)); % 北辰single独家开发，转载请注明出处
end

% 显示KNN性能指标

% 绘制KNN混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(knnCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ...
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized'); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
title('KNN模型混淆矩阵');

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_KNN混淆矩阵.png'));
print(fullfile(figDir, '问题2_KNN混淆矩阵.png'), '-dpng', '-r300');

%% 构建Stacking集成模型
fprintf('构建Stacking集成模型...\n');

% 使用基础模型的预测概率作为元特征 % 代码作者:北辰single，B站同名
% 首先获取训练集上的预测概率
[~, svmScoreTrain] = predict(svmModel, X_train);
[~, rfScoreTrain] = predict(rfModel, X_train);
[~, knnScoreTrain] = predict(knnModel, X_train);
[~, adaboostScoreTrain] = predict(adaboostModel, X_train);
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 将预测概率合并为元特征
metaFeaturesTrain = [svmScoreTrain, rfScoreTrain, knnScoreTrain, adaboostScoreTrain];

% 训练元模型(逻辑回归)
metaModel = fitcecoc(metaFeaturesTrain, y_train, 'Learners', templateLinear());

% 对测试集进行预测
[~, svmScoreTest] = predict(svmModel, X_test); % 代码作者:北辰single，B站同名
[~, rfScoreTest] = predict(rfModel, X_test);
[~, knnScoreTest] = predict(knnModel, X_test);
[~, adaboostScoreTest] = predict(adaboostModel, X_test);

% 构建测试集元特征
metaFeaturesTest = [svmScoreTest, rfScoreTest, knnScoreTest, adaboostScoreTest];
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 使用元模型进行最终预测
[stackingPred, stackingScore] = predict(metaModel, metaFeaturesTest);
stackingAccuracy = sum(stackingPred == y_test) / length(y_test);
fprintf('Stacking集成模型测试集准确率: %.4f\n', stackingAccuracy);

% 计算混淆矩阵
stackingCM = confusionmat(y_test, stackingPred);
stackingCMPercent = 100 * stackingCM ./ sum(stackingCM, 2); % 北辰single独家开发，转载请注明出处

% 计算各类别性能指标
numClasses = size(stackingCM, 1);
stackingPrecision = zeros(numClasses, 1);
stackingRecall = zeros(numClasses, 1);
stackingF1 = zeros(numClasses, 1);

for c = 1:numClasses
    % Precision = TP / (TP + FP) % 版权所有:B站北辰single，请勿抄袭盗用
    stackingPrecision(c) = stackingCM(c, c) / sum(stackingCM(:, c));
    % Recall = TP / (TP + FN)
    stackingRecall(c) = stackingCM(c, c) / sum(stackingCM(c, :));
    % F1 = 2 * Precision * Recall / (Precision + Recall)
    stackingF1(c) = 2 * stackingPrecision(c) * stackingRecall(c) / (stackingPrecision(c) + stackingRecall(c));
end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 显示Stacking性能指标

% 绘制Stacking混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(stackingCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ...
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized');
title('Stacking集成模型混淆矩阵'); % 北辰single独家开发，转载请注明出处

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_Stacking混淆矩阵.png'));
print(fullfile(figDir, '问题2_Stacking混淆矩阵.png'), '-dpng', '-r300');

%% 创建并保存模型性能比较表格
modelNames = {'SVM', '随机森林', 'KNN', 'AdaBoost', 'Stacking集成'};
accuracies = [svmAccuracy, rfAccuracy, knnAccuracy, adaboostAccuracy, stackingAccuracy];
precisions = {svmPrecision, rfPrecision, knnPrecision, adaboostPrecision, stackingPrecision};
recalls = {svmRecall, rfRecall, knnRecall, adaboostRecall, stackingRecall}; % 北辰single独家开发，转载请注明出处
f1Scores = {svmF1, rfF1, knnF1, adaboostF1, stackingF1};

% 绘制模型准确率对比图
figure('Position', [100, 100, 800, 500]);
bar(accuracies * 100);
set(gca, 'XTick', 1:length(modelNames), 'XTickLabel', modelNames);
title('不同模型准确率对比', 'FontSize', 14);
ylabel('准确率 (%)', 'FontSize', 12);
 % B站北辰single原创开发，侵权必究
grid on;
text(1:length(modelNames), accuracies*100 + 1, arrayfun(@(x) [num2str(x*100, '%.2f') '%'], accuracies, 'UniformOutput', false), ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', 'FontSize', 10);

% 保存图像
saveas(gcf, fullfile(figDir, '问题2_模型准确率对比.png'));
print(fullfile(figDir, '问题2_模型准确率对比.png'), '-dpng', '-r300');

% 绘制F1分数对比图
figure('Position', [100, 100, 800, 600]); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
classNames = {'正常', '内圈故障', '外圈故障', '滚动体故障'};
numModels = length(modelNames);
numClasses = length(classNames);
f1Matrix = zeros(numModels, numClasses);
for i = 1:numModels
    f1Matrix(i, :) = f1Scores{i}';
end

bar(f1Matrix * 100); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
set(gca, 'XTick', 1:numModels, 'XTickLabel', modelNames);
title('不同模型各类别F1分数对比', 'FontSize', 14);
ylabel('F1分数 (%)', 'FontSize', 12);
legend(classNames, 'Location', 'best');

grid on;
 % 版权所有:B站北辰single，请勿抄袭盗用
% 保存图像
saveas(gcf, fullfile(figDir, '问题2_模型F1分数对比.png'));
print(fullfile(figDir, '问题2_模型F1分数对比.png'), '-dpng', '-r300');

% 创建性能对比表格
performanceTable = table();
performanceTable.Model = modelNames';
performanceTable.Accuracy = accuracies';
for c = 1:numClasses % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    colName = ['Precision_' classNames{c}];
    performanceTable.(colName) = zeros(numModels, 1);
    for m = 1:numModels
        performanceTable.(colName)(m) = precisions{m}(c);
    end
     % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    colName = ['Recall_' classNames{c}];
    performanceTable.(colName) = zeros(numModels, 1);
    for m = 1:numModels
        performanceTable.(colName)(m) = recalls{m}(c);
    end
     % 版权所有:B站北辰single，请勿抄袭盗用
    colName = ['F1_' classNames{c}];
    performanceTable.(colName) = zeros(numModels, 1);
    for m = 1:numModels
        performanceTable.(colName)(m) = f1Scores{m}(c);
    end
end
 % 版权所有:B站北辰single，请勿抄袭盗用
% 添加平均性能指标
performanceTable.AveragePrecision = zeros(numModels, 1);
performanceTable.AverageRecall = zeros(numModels, 1);
performanceTable.AverageF1 = zeros(numModels, 1);

for m = 1:numModels % 版权所有:B站北辰single，请勿抄袭盗用
    performanceTable.AveragePrecision(m) = mean(precisions{m});
    performanceTable.AverageRecall(m) = mean(recalls{m});
    performanceTable.AverageF1(m) = mean(f1Scores{m});
end

% 保存性能表格
writetable(performanceTable, fullfile(resultDir, '问题2_模型性能对比.xlsx'));

% 创建并保存混淆矩阵表格
confusionMatrices = struct(); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
confusionMatrices.SVM = svmCM;
confusionMatrices.RF = rfCM;
confusionMatrices.KNN = knnCM;
confusionMatrices.AdaBoost = adaboostCM;
confusionMatrices.Stacking = stackingCM;

save(fullfile(resultDir, '问题2_混淆矩阵.mat'), 'confusionMatrices');

% 保存训练好的模型
trainedModels = struct(); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
trainedModels.SVM = svmModel;
trainedModels.SVMAccuracy = svmAccuracy;
trainedModels.RF = rfModel;
trainedModels.RFAccuracy = rfAccuracy;
trainedModels.KNN = knnModel;
trainedModels.KNNAccuracy = knnAccuracy;
trainedModels.AdaBoost = adaboostModel;
trainedModels.AdaBoostAccuracy = adaboostAccuracy; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
trainedModels.MetaModel = metaModel;
trainedModels.StackingAccuracy = stackingAccuracy;

save(fullfile(resultDir, '问题2_训练模型.mat'), 'trainedModels');

fprintf('模型训练和评估完成！结果已保存至%s目录\n', resultDir);

%% 交叉验证评估 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
fprintf('对AdaBoost模型进行交叉验证...\n');

% 执行交叉验证
partitionedModel = crossval(adaboostModel, 'KFold', numFolds);

% 计算验证预测
[validationPredictions, validationScores] = kfoldPredict(partitionedModel);

% 计算验证准确度 % 版权所有:B站北辰single，请勿抄袭盗用
validationAccuracy = 1 - kfoldLoss(partitionedModel, 'LossFun', 'ClassifError');
fprintf('AdaBoost交叉验证准确率: %.4f\n', validationAccuracy);

% 保存交叉验证结果
cvResults = struct();
cvResults.AdaBoostAccuracy = validationAccuracy; % 版权所有:B站北辰single，请勿抄袭盗用
cvResults.Predictions = validationPredictions;
cvResults.TrueLabels = y_train;
cvResults.Scores = validationScores;

save(fullfile(resultDir, '问题2_交叉验证结果.mat'), 'cvResults');

% 计算交叉验证混淆矩阵 % B站北辰single原创开发，侵权必究
cvCM = confusionmat(y_train, validationPredictions);

% 绘制交叉验证混淆矩阵
figure('Position', [100, 100, 600, 500]);
confusionchart(cvCM, {'正常', '内圈故障', '外圈故障', '滚动体故障'}, ...
              'RowSummary', 'row-normalized', ...
              'ColumnSummary', 'column-normalized');
title('AdaBoost交叉验证混淆矩阵');
 % B站北辰single原创开发，侵权必究
% 保存图像
saveas(gcf, fullfile(figDir, '问题2_AdaBoost交叉验证混淆矩阵.png'));
print(fullfile(figDir, '问题2_AdaBoost交叉验证混淆矩阵.png'), '-dpng', '-r300');