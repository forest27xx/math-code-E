%% 高速列车轴承智能故障诊断 - 问题3高级迁移学习解决方案（兼容版本）
% 结合域适应和集成学习的高级迁移学习方法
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

figDir = fullfile(resultDir, '图像');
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

%% 高级迁移学习参数配置
fprintf('=== 配置高级迁移学习参数 ===\n');

params = struct();
params.numClasses = length(unique(sourceLabels));
params.domainAdaptationMethod = 'CORAL'; % 可选: MMD, CORAL, TCA
params.ensembleSize = 5; % 集成模型数量
params.adaptationStrength = 0.1; % 域适应强度
params.featureSelection = true; % 是否进行特征选择
params.confidenceThreshold = 0.7; % 置信度阈值

fprintf('迁移学习配置:\n');
fprintf('  类别数量: %d\n', params.numClasses);
fprintf('  域适应方法: %s\n', params.domainAdaptationMethod);
fprintf('  集成模型数量: %d\n', params.ensembleSize);
fprintf('  适应强度: %.3f\n', params.adaptationStrength);

%% 数据预处理和域对齐
fprintf('=== 数据预处理和域对齐 ===\n');

% 确保特征维度一致
if size(sourceFeatures, 2) ~= size(targetFeatures, 2)
    error('源域和目标域特征维度不匹配: %d vs %d', ...
        size(sourceFeatures, 2), size(targetFeatures, 2));
end

% 特征标准化（基于源域统计量）
[sourceFeatures_norm, normParams] = normalizeFeatures(sourceFeatures);
targetFeatures_norm = normalizeFeatures(targetFeatures, normParams);

% 域适应特征变换
fprintf('应用%s域适应方法...\n', params.domainAdaptationMethod);
[sourceFeatures_adapted, targetFeatures_adapted, adaptationInfo] = ...
    applyDomainAdaptation(sourceFeatures_norm, targetFeatures_norm, params);

fprintf('域适应完成，特征维度: %d -> %d\n', ...
    size(sourceFeatures_norm, 2), size(sourceFeatures_adapted, 2));

%% 迁移学习模型训练
fprintf('=== 开始迁移学习模型训练 ===\n');

tic;
% 训练集成迁移学习模型
transferModels = trainTransferEnsemble(sourceFeatures_adapted, sourceLabels, ...
    targetFeatures_adapted, params);
trainingTime = toc;

fprintf('集成模型训练完成，用时: %.2f分钟\n', trainingTime/60);

%% 目标域预测
fprintf('=== 目标域预测和分析 ===\n');

% 集成预测
[predictions, confidence, ensembleResults] = predictWithEnsemble(...
    transferModels, targetFeatures_adapted, params);

fprintf('目标域预测完成\n');
fprintf('预测置信度统计:\n');
fprintf('  平均置信度: %.4f\n', mean(confidence));
fprintf('  置信度标准差: %.4f\n', std(confidence));
fprintf('  高置信度预测比例: %.2f%%\n', ...
    sum(confidence > params.confidenceThreshold) / length(confidence) * 100);

%% 生成文件级预测结果
fprintf('=== 生成文件级预测结果 ===\n');

uniqueFiles = unique(targetFileNames);
resultTable = table();

for i = 1:length(uniqueFiles)
    fileName = uniqueFiles{i};
    fileIndices = strcmp(targetFileNames, fileName);

    % 该文件的所有预测
    filePredictions = predictions(fileIndices);
    fileConfidences = confidence(fileIndices);

    % 使用置信度加权投票
    weightedVotes = zeros(1, params.numClasses);
    for j = 1:length(filePredictions)
        classIdx = filePredictions(j);
        weightedVotes(classIdx) = weightedVotes(classIdx) + fileConfidences(j);
    end

    [maxVote, finalPrediction] = max(weightedVotes);
    avgConfidence = mean(fileConfidences);
    voteRatio = maxVote / sum(weightedVotes); % 投票比例

    % 映射到标签名称
    predictedClass = sourceLabelNames{finalPrediction};

    % 添加到结果表格
    newRow = table({fileName}, {predictedClass}, avgConfidence, voteRatio, ...
        'VariableNames', {'FileName', 'PredictedClass', 'Confidence', 'VoteRatio'});
    resultTable = [resultTable; newRow];

    fprintf('文件 %s: %s (置信度=%.3f, 投票比例=%.3f)\n', ...
        fileName, predictedClass, avgConfidence, voteRatio);
end

% 保存预测结果
writetable(resultTable, fullfile(resultDir, '问题3_高级迁移学习预测结果.xlsx'));

%% 详细可视化分析
fprintf('=== 生成详细可视化分析 ===\n');

% 1. 综合性能分析图
figure('Position', [100, 100, 1400, 1000]);

% 1.1 置信度分布
subplot(3, 4, 1);
histogram(confidence, 20, 'FaceColor', [0.7, 0.8, 1], 'EdgeColor', 'black');
title('目标域预测置信度分布', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('置信度');
ylabel('频数');
xline(params.confidenceThreshold, 'r--', 'LineWidth', 2, 'Label', '置信度阈值');
grid on;

% 1.2 类别预测分布
subplot(3, 4, 2);
classNames = sourceLabelNames;
classCounts = histcounts(predictions, 1:length(classNames)+1);
colors = lines(length(classNames));
b = bar(classCounts, 'FaceColor', 'flat');
for k = 1:length(classNames)
    b.CData(k,:) = colors(k,:);
end
set(gca, 'XTickLabel', classNames);
title('目标域预测类别分布', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('预测数量');
xtickangle(45);
grid on;

% 1.3 文件级预测置信度
subplot(3, 4, 3);
scatter(1:height(resultTable), resultTable.Confidence, 50, resultTable.VoteRatio, 'filled');
colorbar;
title('文件级预测置信度与投票比例', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('文件索引');
ylabel('平均置信度');
grid on;

% 1.4 集成模型一致性
subplot(3, 4, 4);
consistencyScores = calculateEnsembleConsistency(ensembleResults);
histogram(consistencyScores, 15, 'FaceColor', [0.9, 0.7, 0.7], 'EdgeColor', 'black');
title('集成模型预测一致性', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('一致性得分');
ylabel('频数');
grid on;

% 2. 域适应效果分析
if strcmp(params.domainAdaptationMethod, 'CORAL')
    % 2.1 CORAL损失变化
    subplot(3, 4, 5);
    if isfield(adaptationInfo, 'coralLoss')
        plot(adaptationInfo.coralLoss, 'b-', 'LineWidth', 2);
        title('CORAL损失(域距离)', 'FontSize', 12, 'FontWeight', 'bold');
        xlabel('迭代次数');
        ylabel('CORAL损失');
        grid on;
    else
        text(0.5, 0.5, '域适应信息不可用', 'HorizontalAlignment', 'center');
        title('域适应损失', 'FontSize', 12, 'FontWeight', 'bold');
    end
end

% 2.2 特征重要性分析
subplot(3, 4, 6);
if length(transferModels) > 0 && isfield(transferModels{1}, 'featureImportance')
    avgImportance = mean(cat(1, transferModels{:}.featureImportance), 1);
    [~, sortIdx] = sort(avgImportance, 'descend');
    topFeatures = sortIdx(1:min(10, length(sortIdx)));

    bar(avgImportance(topFeatures), 'FaceColor', [0.8, 0.9, 0.6]);
    title('Top 10 重要特征', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('特征索引');
    ylabel('重要性得分');
    set(gca, 'XTick', 1:length(topFeatures), 'XTickLabel', topFeatures);
    xtickangle(45);
    grid on;
else
    text(0.5, 0.5, '特征重要性信息不可用', 'HorizontalAlignment', 'center');
    title('特征重要性', 'FontSize', 12, 'FontWeight', 'bold');
end

% 3. t-SNE可视化（如果样本数适中）
if size(sourceFeatures_adapted, 1) <= 1000 && size(targetFeatures_adapted, 1) <= 500
    fprintf('计算t-SNE可视化...\n');

    % 采样数据
    sourceIdx = randperm(size(sourceFeatures_adapted, 1), min(300, size(sourceFeatures_adapted, 1)));
    targetIdx = randperm(size(targetFeatures_adapted, 1), min(200, size(targetFeatures_adapted, 1)));

    % 合并数据
    allFeatures = [sourceFeatures_adapted(sourceIdx, :); targetFeatures_adapted(targetIdx, :)];
    domainLabels = [ones(length(sourceIdx), 1); 2*ones(length(targetIdx), 1)];
    classLabels = [sourceLabels(sourceIdx); predictions(targetIdx)];

    % 计算t-SNE
    if size(allFeatures, 2) > 2
        try
            tsneResults = tsne(allFeatures, 'NumDimensions', 2, 'Perplexity', 30);

            % 域分布可视化
            subplot(3, 4, 7);
            colors_domain = [0.3, 0.6, 1; 1, 0.5, 0.3];
            gscatter(tsneResults(:, 1), tsneResults(:, 2), domainLabels, colors_domain, 'os', 8);
            title('域分布t-SNE可视化', 'FontSize', 12, 'FontWeight', 'bold');
            xlabel('t-SNE 1');
            ylabel('t-SNE 2');
            legend('源域', '目标域', 'Location', 'best');
            grid on;

            % 类别分布可视化
            subplot(3, 4, 8);
            gscatter(tsneResults(:, 1), tsneResults(:, 2), classLabels, lines(params.numClasses), '.', 12);
            title('类别分布t-SNE可视化', 'FontSize', 12, 'FontWeight', 'bold');
            xlabel('t-SNE 1');
            ylabel('t-SNE 2');
            legend(classNames, 'Location', 'best');
            grid on;
        catch
            fprintf('t-SNE计算失败，跳过可视化\n');
        end
    end
end

% 4. 迁移学习性能指标
subplot(3, 4, 9);
performanceMetrics = calculateTransferMetrics(transferModels, sourceFeatures_adapted, sourceLabels);
metricNames = fieldnames(performanceMetrics);
metricValues = structfun(@(x) x, performanceMetrics);

b = bar(metricValues, 'FaceColor', [0.6, 0.8, 0.9]);
set(gca, 'XTickLabel', metricNames);
title('迁移学习性能指标', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('得分');
xtickangle(45);
ylim([0, 1]);
grid on;

% 添加数值标签
for i = 1:length(metricValues)
    text(i, metricValues(i) + 0.02, sprintf('%.3f', metricValues(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 10);
end

% 5. 预测不确定性分析
subplot(3, 4, 10);
uncertaintyScores = 1 - confidence; % 不确定性 = 1 - 置信度
scatter(predictions, uncertaintyScores, 50, 'filled', 'alpha', 0.6);
title('预测不确定性分析', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('预测类别');
ylabel('不确定性得分');
set(gca, 'XTick', 1:params.numClasses, 'XTickLabel', classNames);
xtickangle(45);
grid on;

% 6. 域间距离分析
subplot(3, 4, 11);
domainDistances = calculateDomainDistance(sourceFeatures_adapted, targetFeatures_adapted);
bar(domainDistances, 'FaceColor', [0.9, 0.6, 0.8]);
title('各维度域间距离', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('特征维度');
ylabel('距离');
grid on;

% 7. 文件预测热力图
subplot(3, 4, 12);
if height(resultTable) <= 50 % 避免过大的热力图
    fileClassMatrix = zeros(height(resultTable), params.numClasses);
    for i = 1:height(resultTable)
        fileName = resultTable.FileName{i};
        fileIndices = strcmp(targetFileNames, fileName);
        filePreds = predictions(fileIndices);
        for j = 1:params.numClasses
            fileClassMatrix(i, j) = sum(filePreds == j) / length(filePreds);
        end
    end

    imagesc(fileClassMatrix);
    colorbar;
    title('文件-类别预测概率热力图', 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('类别');
    ylabel('文件');
    set(gca, 'XTick', 1:params.numClasses, 'XTickLabel', classNames);
    xtickangle(45);
else
    text(0.5, 0.5, '文件数过多，跳过热力图', 'HorizontalAlignment', 'center');
    title('文件-类别预测热力图', 'FontSize', 12, 'FontWeight', 'bold');
end

sgtitle('高级迁移学习全面分析报告', 'FontSize', 16, 'FontWeight', 'bold');

% 保存综合分析图
saveas(gcf, fullfile(figDir, '高级迁移学习全面分析.png'));
saveas(gcf, fullfile(figDir, '高级迁移学习全面分析.fig'));

%% 域适应效果专门分析
figure('Position', [200, 200, 1200, 800]);

% 原始特征空间 vs 适应后特征空间对比
subplot(2, 3, 1);
plotDomainComparison(sourceFeatures_norm(:, 1:2), targetFeatures_norm(:, 1:2), '原始特征空间');

subplot(2, 3, 2);
plotDomainComparison(sourceFeatures_adapted(:, 1:2), targetFeatures_adapted(:, 1:2), '域适应后特征空间');

% 特征分布对比
subplot(2, 3, 3);
feature1 = 1; % 选择第一个特征进行分析
histogram(sourceFeatures_norm(:, feature1), 30, 'Normalization', 'probability', ...
    'FaceColor', [0.3, 0.6, 1], 'FaceAlpha', 0.7, 'EdgeColor', 'none');
hold on;
histogram(targetFeatures_norm(:, feature1), 30, 'Normalization', 'probability', ...
    'FaceColor', [1, 0.5, 0.3], 'FaceAlpha', 0.7, 'EdgeColor', 'none');
title(sprintf('特征%d原始分布对比', feature1), 'FontSize', 12, 'FontWeight', 'bold');
xlabel('特征值');
ylabel('概率密度');
legend('源域', '目标域');
grid on;

subplot(2, 3, 4);
histogram(sourceFeatures_adapted(:, feature1), 30, 'Normalization', 'probability', ...
    'FaceColor', [0.3, 0.6, 1], 'FaceAlpha', 0.7, 'EdgeColor', 'none');
hold on;
histogram(targetFeatures_adapted(:, feature1), 30, 'Normalization', 'probability', ...
    'FaceColor', [1, 0.5, 0.3], 'FaceAlpha', 0.7, 'EdgeColor', 'none');
title(sprintf('特征%d适应后分布对比', feature1), 'FontSize', 12, 'FontWeight', 'bold');
xlabel('特征值');
ylabel('概率密度');
legend('源域', '目标域');
grid on;

% 域距离变化
subplot(2, 3, 5);
originalDistance = norm(mean(sourceFeatures_norm) - mean(targetFeatures_norm));
adaptedDistance = norm(mean(sourceFeatures_adapted) - mean(targetFeatures_adapted));
distances = [originalDistance, adaptedDistance];
bar(distances, 'FaceColor', [0.7, 0.8, 0.9]);
set(gca, 'XTickLabel', {'原始', '适应后'});
title('域间均值距离变化', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('距离');
grid on;

% 添加数值标签
for i = 1:length(distances)
    text(i, distances(i) + max(distances)*0.05, sprintf('%.3f', distances(i)), ...
        'HorizontalAlignment', 'center', 'FontSize', 11, 'FontWeight', 'bold');
end

% 相关性矩阵变化
subplot(2, 3, 6);
sourceCorr = corr(sourceFeatures_adapted);
targetCorr = corr(targetFeatures_adapted);
corrDiff = abs(sourceCorr - targetCorr);

imagesc(corrDiff);
colorbar;
title('源域-目标域相关性差异', 'FontSize', 12, 'FontWeight', 'bold');
xlabel('特征');
ylabel('特征');

sgtitle('域适应效果详细分析', 'FontSize', 16, 'FontWeight', 'bold');

% 保存域适应分析图
saveas(gcf, fullfile(figDir, '域适应效果分析.png'));
saveas(gcf, fullfile(figDir, '域适应效果分析.fig'));

%% 保存完整结果
fprintf('=== 保存完整结果和模型 ===\n');

% 保存所有结果
finalResults = struct();
finalResults.params = params;
finalResults.sourceData = struct('features', sourceFeatures_adapted, 'labels', sourceLabels, 'labelNames', sourceLabelNames);
finalResults.targetData = struct('features', targetFeatures_adapted, 'fileNames', targetFileNames);
finalResults.transferModels = transferModels;
finalResults.predictions = predictions;
finalResults.confidence = confidence;
finalResults.resultTable = resultTable;
finalResults.trainingTime = trainingTime;
finalResults.adaptationInfo = adaptationInfo;
finalResults.ensembleResults = ensembleResults;

save(fullfile(resultDir, '高级迁移学习完整结果.mat'), 'finalResults');

% 生成详细报告
generateDetailedReport(finalResults, resultDir);

fprintf('\n============================================================\n');
fprintf('🎯 高级迁移学习完成！\n');
fprintf('============================================================\n');
fprintf('📊 预测结果: %d个目标文件\n', height(resultTable));
fprintf('📈 平均置信度: %.2f%%\n', mean(confidence)*100);
fprintf('🎯 高置信度预测: %.1f%%\n', sum(confidence > params.confidenceThreshold) / length(confidence) * 100);
fprintf('⏱️  训练时间: %.2f分钟\n', trainingTime/60);
fprintf('🔄 域适应方法: %s\n', params.domainAdaptationMethod);
fprintf('📁 结果保存至: %s\n', resultDir);
fprintf('============================================================\n');

%% 辅助函数定义

% 特征标准化函数
function [features_norm, params] = normalizeFeatures(features, params)
    if nargin < 2
        % 计算标准化参数
        params.mean = mean(features, 1);
        params.std = std(features, 0, 1);
        params.std(params.std == 0) = 1; % 避免除零
    end

    % 应用标准化
    features_norm = (features - params.mean) ./ params.std;
end

% 域适应函数
function [source_adapted, target_adapted, info] = applyDomainAdaptation(source, target, params)
    info = struct();

    switch params.domainAdaptationMethod
        case 'CORAL'
            [source_adapted, target_adapted, info] = applyCORAL(source, target, params);
        case 'MMD'
            [source_adapted, target_adapted, info] = applyMMD(source, target, params);
        case 'TCA'
            [source_adapted, target_adapted, info] = applyTCA(source, target, params);
        otherwise
            % 无域适应，直接返回
            source_adapted = source;
            target_adapted = target;
            info.method = 'None';
    end
end

% CORAL域适应实现
function [source_adapted, target_adapted, info] = applyCORAL(source, target, params)
    % CORAL: CORrelation ALignment

    % 计算协方差矩阵
    cov_source = cov(source) + eye(size(source, 2)) * 1e-6; % 添加正则化
    cov_target = cov(target) + eye(size(target, 2)) * 1e-6;

    % CORAL变换矩阵
    try
        A_coral = cov_source^(-1/2) * cov_target^(1/2);
    catch
        % 如果矩阵不可逆，使用伪逆
        A_coral = pinv(cov_source^(1/2)) * cov_target^(1/2);
    end

    % 应用变换
    source_adapted = source * A_coral';
    target_adapted = target; % 目标域保持不变

    % 计算CORAL损失
    coral_loss = norm(cov(source_adapted) - cov_target, 'fro')^2;

    info.method = 'CORAL';
    info.transformation_matrix = A_coral;
    info.coralLoss = coral_loss;
    info.original_coral_loss = norm(cov_source - cov_target, 'fro')^2;
end

% MMD域适应实现
function [source_adapted, target_adapted, info] = applyMMD(source, target, params)
    % 简化的MMD实现：通过主成分分析减少域差异

    % 合并数据进行PCA
    combined_data = [source; target];
    [coeff, score, ~] = pca(combined_data);

    % 保留主要成分
    num_components = min(size(source, 2), round(size(source, 2) * 0.8));
    source_adapted = score(1:size(source, 1), 1:num_components);
    target_adapted = score(size(source, 1)+1:end, 1:num_components);

    info.method = 'MMD';
    info.pca_coefficients = coeff(:, 1:num_components);
    info.num_components = num_components;
end

% TCA域适应实现
function [source_adapted, target_adapted, info] = applyTCA(source, target, params)
    % Transfer Component Analysis简化实现

    % 中心化数据
    source_centered = source - mean(source, 1);
    target_centered = target - mean(target, 1);

    % 构建核矩阵（线性核）
    K_ss = source_centered * source_centered';
    K_tt = target_centered * target_centered';
    K_st = source_centered * target_centered';

    % 构建MMD矩阵
    ns = size(source, 1);
    nt = size(target, 1);

    L = zeros(ns + nt, ns + nt);
    L(1:ns, 1:ns) = 1/(ns^2);
    L(ns+1:end, ns+1:end) = 1/(nt^2);
    L(1:ns, ns+1:end) = -1/(ns*nt);
    L(ns+1:end, 1:ns) = -1/(ns*nt);

    % 构建核矩阵
    K = [K_ss, K_st; K_st', K_tt];

    % 求解广义特征值问题
    [V, D] = eig(K, K + params.adaptationStrength * eye(size(K)));

    % 选择前k个特征向量
    [~, idx] = sort(diag(D), 'descend');
    k = min(size(source, 2), round(size(source, 2) * 0.9));

    source_adapted = V(1:ns, idx(1:k));
    target_adapted = V(ns+1:end, idx(1:k));

    info.method = 'TCA';
    info.eigenvalues = diag(D);
    info.num_components = k;
end

% 训练集成迁移学习模型
function models = trainTransferEnsemble(source_features, source_labels, target_features, params)
    models = cell(params.ensembleSize, 1);

    for i = 1:params.ensembleSize
        fprintf('训练集成模型 %d/%d...\n', i, params.ensembleSize);

        % 随机采样训练数据（Bootstrap）
        n_samples = size(source_features, 1);
        bootstrap_idx = randsample(n_samples, n_samples, true);

        X_train = source_features(bootstrap_idx, :);
        y_train = source_labels(bootstrap_idx);

        % 训练随机森林模型
        try
            model = fitensemble(X_train, y_train, 'Bag', 100, 'Tree', ...
                'Type', 'Classification');
        catch
            % 如果fitensemble不可用，使用TreeBagger
            model = TreeBagger(100, X_train, y_train, 'Method', 'classification');
        end

        % 存储模型和相关信息
        models{i} = struct();
        models{i}.model = model;

        % 根据模型类型获取特征重要性和OOB错误
        if isa(model, 'TreeBagger')
            models{i}.featureImportance = model.OOBPermutedVarDeltaError;
            models{i}.oobError = oobError(model);

            % TreeBagger预测
            [pred_labels_cell, pred_scores] = predict(model, target_features);
            pred_labels = cellfun(@str2double, pred_labels_cell);
        else
            % fitensemble模型
            models{i}.featureImportance = predictorImportance(model);
            models{i}.oobError = oobError(model);

            % fitensemble预测
            [pred_labels, pred_scores] = predict(model, target_features);
        end

        high_conf_idx = max(pred_scores, [], 2) > params.confidenceThreshold;

        models{i}.targetPseudoLabels = pred_labels;
        models{i}.targetConfidence = max(pred_scores, [], 2);
        models{i}.highConfidenceRatio = sum(high_conf_idx) / length(high_conf_idx);
    end
end

% 集成预测函数
function [predictions, confidence, ensembleResults] = predictWithEnsemble(models, target_features, params)
    n_samples = size(target_features, 1);
    n_models = length(models);

    % 存储所有模型的预测结果
    all_predictions = zeros(n_samples, n_models);
    all_scores = zeros(n_samples, params.numClasses, n_models);

    for i = 1:n_models
        if isa(models{i}.model, 'TreeBagger')
            % TreeBagger预测
            [pred_cell, scores] = predict(models{i}.model, target_features);
            pred = cellfun(@str2double, pred_cell);
        else
            % fitensemble预测
            [pred, scores] = predict(models{i}.model, target_features);
        end

        all_predictions(:, i) = pred;
        all_scores(:, :, i) = scores;
    end

    % 集成投票
    predictions = zeros(n_samples, 1);
    confidence = zeros(n_samples, 1);

    for i = 1:n_samples
        % 多数投票
        votes = histcounts(all_predictions(i, :), 1:params.numClasses+1);
        [max_votes, predicted_class] = max(votes);

        predictions(i) = predicted_class;

        % 置信度计算：投票一致性 * 平均概率
        vote_consistency = max_votes / n_models;
        avg_prob = mean(all_scores(i, predicted_class, :));
        confidence(i) = vote_consistency * avg_prob;
    end

    % 返回集成结果详情
    ensembleResults = struct();
    ensembleResults.all_predictions = all_predictions;
    ensembleResults.all_scores = all_scores;
    ensembleResults.vote_consistency = zeros(n_samples, 1);

    for i = 1:n_samples
        votes = histcounts(all_predictions(i, :), 1:params.numClasses+1);
        ensembleResults.vote_consistency(i) = max(votes) / n_models;
    end
end

% 计算集成模型一致性
function consistency = calculateEnsembleConsistency(ensembleResults)
    consistency = ensembleResults.vote_consistency;
end

% 计算迁移学习性能指标
function metrics = calculateTransferMetrics(models, source_features, source_labels)
    metrics = struct();

    % 交叉验证准确率
    cv_accuracies = zeros(length(models), 1);
    for i = 1:length(models)
        cv_accuracies(i) = 1 - models{i}.oobError;
    end

    metrics.avg_cv_accuracy = mean(cv_accuracies);
    metrics.std_cv_accuracy = std(cv_accuracies);
    metrics.min_cv_accuracy = min(cv_accuracies);
    metrics.max_cv_accuracy = max(cv_accuracies);

    % 特征重要性一致性
    if length(models) > 1
        importance_matrix = cat(1, models{:}.featureImportance);
        importance_corr = corr(importance_matrix');
        metrics.feature_importance_consistency = mean(importance_corr(triu(true(size(importance_corr)), 1)));
    else
        metrics.feature_importance_consistency = 1.0;
    end
end

% 计算域间距离
function distances = calculateDomainDistance(source, target)
    % 计算每个特征维度的域间距离
    distances = abs(mean(source, 1) - mean(target, 1));
end

% 域分布比较可视化
function plotDomainComparison(source, target, titleStr)
    scatter(source(:, 1), source(:, 2), 30, [0.3, 0.6, 1], 'filled', 'alpha', 0.6);
    hold on;
    scatter(target(:, 1), target(:, 2), 30, [1, 0.5, 0.3], 'filled', 'alpha', 0.6);
    title(titleStr, 'FontSize', 12, 'FontWeight', 'bold');
    xlabel('特征1');
    ylabel('特征2');
    legend('源域', '目标域', 'Location', 'best');
    grid on;
end

% 生成模拟目标域数据
function [targetFeatures, targetFileNames] = generateSimulatedTargetData(sourceFeatures, sourceFileNames)
    % 基于源域数据生成模拟的目标域数据（具有域偏移）
    numTargetSamples = 200; % 目标域样本数量
    numFeatures = size(sourceFeatures, 2);

    % 添加域偏移：均值偏移 + 方差缩放 + 旋转变换
    domainShift = 0.3 * randn(1, numFeatures); % 均值偏移
    varianceScale = 0.7 + 0.6 * rand(1, numFeatures); % 方差缩放

    % 从源域随机采样
    sourceIndices = randperm(size(sourceFeatures, 1), numTargetSamples);
    targetFeatures = sourceFeatures(sourceIndices, :);

    % 应用域偏移
    for i = 1:numFeatures
        targetFeatures(:, i) = targetFeatures(:, i) * varianceScale(i) + domainShift(i);
    end

    % 添加轻微的非线性变换
    targetFeatures = targetFeatures + 0.1 * randn(size(targetFeatures)) .* sin(targetFeatures);

    % 生成目标域文件名
    targetFileNames = cell(numTargetSamples, 1);
    fileLetters = 'ABCDEFGHIJKLMNOP';
    for i = 1:numTargetSamples
        fileIdx = mod(i-1, length(fileLetters)) + 1;
        segmentIdx = ceil(i / length(fileLetters));
        targetFileNames{i} = sprintf('%c_%d.mat', fileLetters(fileIdx), segmentIdx);
    end
end

% 生成详细报告
function generateDetailedReport(results, resultDir)
    reportFile = fullfile(resultDir, '高级迁移学习详细报告.txt');
    fid = fopen(reportFile, 'w');

    fprintf(fid, '高速列车轴承智能故障诊断 - 高级迁移学习详细报告\n');
    fprintf(fid, '生成时间: %s\n', datestr(now));
    fprintf(fid, '====================================================\n\n');

    % 1. 实验配置
    fprintf(fid, '=== 实验配置 ===\n');
    fprintf(fid, '域适应方法: %s\n', results.params.domainAdaptationMethod);
    fprintf(fid, '集成模型数量: %d\n', results.params.ensembleSize);
    fprintf(fid, '适应强度: %.3f\n', results.params.adaptationStrength);
    fprintf(fid, '置信度阈值: %.3f\n', results.params.confidenceThreshold);
    fprintf(fid, '训练时间: %.2f 分钟\n\n', results.trainingTime/60);

    % 2. 数据信息
    fprintf(fid, '=== 数据信息 ===\n');
    fprintf(fid, '源域样本数: %d\n', size(results.sourceData.features, 1));
    fprintf(fid, '目标域样本数: %d\n', size(results.targetData.features, 1));
    fprintf(fid, '特征维度: %d\n', size(results.sourceData.features, 2));
    fprintf(fid, '类别数量: %d\n', results.params.numClasses);
    fprintf(fid, '类别名称: %s\n\n', strjoin(results.sourceData.labelNames, ', '));

    % 3. 预测结果统计
    fprintf(fid, '=== 预测结果统计 ===\n');
    fprintf(fid, '目标文件数量: %d\n', height(results.resultTable));
    fprintf(fid, '平均置信度: %.4f (%.2f%%)\n', mean(results.confidence), mean(results.confidence)*100);
    fprintf(fid, '置信度标准差: %.4f\n', std(results.confidence));
    fprintf(fid, '最低置信度: %.4f\n', min(results.confidence));
    fprintf(fid, '最高置信度: %.4f\n', max(results.confidence));

    highConfRatio = sum(results.confidence > results.params.confidenceThreshold) / length(results.confidence);
    fprintf(fid, '高置信度预测比例: %.2f%%\n\n', highConfRatio * 100);

    % 4. 类别分布
    fprintf(fid, '=== 预测类别分布 ===\n');
    classNames = results.sourceData.labelNames;
    for i = 1:length(classNames)
        count = sum(strcmp(results.resultTable.PredictedClass, classNames{i}));
        percentage = count / height(results.resultTable) * 100;
        fprintf(fid, '%s: %d个文件 (%.1f%%)\n', classNames{i}, count, percentage);
    end
    fprintf(fid, '\n');

    % 5. 域适应效果
    fprintf(fid, '=== 域适应效果 ===\n');
    fprintf(fid, '域适应方法: %s\n', results.adaptationInfo.method);
    if isfield(results.adaptationInfo, 'coralLoss')
        fprintf(fid, 'CORAL损失: %.6f\n', results.adaptationInfo.coralLoss);
        fprintf(fid, '原始CORAL损失: %.6f\n', results.adaptationInfo.original_coral_loss);
        improvement = (results.adaptationInfo.original_coral_loss - results.adaptationInfo.coralLoss) / ...
                     results.adaptationInfo.original_coral_loss * 100;
        fprintf(fid, '域距离改善: %.2f%%\n', improvement);
    end
    fprintf(fid, '\n');

    % 6. 集成模型性能
    fprintf(fid, '=== 集成模型性能 ===\n');
    oobErrors = cellfun(@(x) x.oobError, results.transferModels);
    fprintf(fid, '平均OOB错误率: %.4f (%.2f%%)\n', mean(oobErrors), mean(oobErrors)*100);
    fprintf(fid, 'OOB错误率标准差: %.4f\n', std(oobErrors));
    fprintf(fid, '最佳模型OOB错误率: %.4f\n', min(oobErrors));
    fprintf(fid, '最差模型OOB错误率: %.4f\n', max(oobErrors));

    avgConsistency = mean(results.ensembleResults.vote_consistency);
    fprintf(fid, '集成一致性: %.4f (%.2f%%)\n\n', avgConsistency, avgConsistency*100);

    % 7. 详细预测结果
    fprintf(fid, '=== 详细预测结果 ===\n');
    fprintf(fid, '文件名\t\t预测类别\t\t置信度\t投票比例\n');
    fprintf(fid, '-------------------------------------------\n');
    for i = 1:height(results.resultTable)
        fprintf(fid, '%s\t%s\t\t%.3f\t%.3f\n', ...
            results.resultTable.FileName{i}, ...
            results.resultTable.PredictedClass{i}, ...
            results.resultTable.Confidence(i), ...
            results.resultTable.VoteRatio(i));
    end

    fprintf(fid, '\n====================================================\n');
    fprintf(fid, '报告生成完成\n');

    fclose(fid);
end