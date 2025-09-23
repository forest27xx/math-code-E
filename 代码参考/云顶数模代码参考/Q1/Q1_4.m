clc; clear; close all;

% 加载数据
DE_data_12kHz = load("12kHz_DE_data.mat",'formattedData').formattedData;
FE_data_12kHz = load("12kHz_FE_data.mat",'formattedData').formattedData;
DE_data_48kHz = load("48kHz_DE_data.mat",'formattedData').formattedData;
Normal_data_48kHz = load("48kHz_Normal_data.mat",'formattedData').formattedData;

% 删除不需要的列
DE_data_12kHz = removevars(DE_data_12kHz, {'BA_time', 'FE_time'});
FE_data_12kHz = removevars(FE_data_12kHz, {'BA_time', 'DE_time'});
DE_data_48kHz = removevars(DE_data_48kHz, {'FE_time'});
DE_data_12kHz.Properties.VariableNames(strcmp(DE_data_12kHz.Properties.VariableNames, "DE_time")) = "acc_time";
FE_data_12kHz.Properties.VariableNames(strcmp(FE_data_12kHz.Properties.VariableNames, "FE_time")) = "acc_time";
DE_data_48kHz.Properties.VariableNames(strcmp(DE_data_48kHz.Properties.VariableNames, "DE_time")) = "acc_time";

% 提取所有数据集中非OR故障的数据作为参考
nonOR_data = [
    DE_data_12kHz(~strcmp(DE_data_12kHz.WorkStatus, 'OR'), :);
    FE_data_12kHz(~strcmp(FE_data_12kHz.WorkStatus, 'OR'), :);
    DE_data_48kHz(~strcmp(DE_data_48kHz.WorkStatus, 'OR'), :)
];

% 提取特征函数 - 使用更全面的特征集
extractFeatures = @(signal) [
    rms(signal), ...               % RMS值
    kurtosis(signal), ...          % 峭度
    peak2peak(signal), ...         % 峰峰值
    mean(signal), ...              % 均值
    std(signal), ...               % 标准差
    max(signal) - min(signal), ... % 范围
    skewness(signal), ...          % 偏度
    entropy(signal), ...           % 熵
    sum(abs(diff(signal))) ...     % 总变差
];

% ===== 1) 用非 OR 原始特征计算统一标准化参数 =====
nonOR_features_raw = cell2mat(cellfun(@(x) extractFeatures(x), nonOR_data.acc_time, 'UniformOutput', false));
mu_nonOR = mean(nonOR_features_raw, 1);
sigma_nonOR = std(nonOR_features_raw, 0, 1);
% 防止除零：对零方差列做保护
sigma_nonOR(sigma_nonOR == 0) = eps;

% 用同一参数把非 OR 标准化（得到基准云）
nonOR_features = (nonOR_features_raw - mu_nonOR) ./ sigma_nonOR;
ref_feature = mean(nonOR_features, 1);

% ===== 2) 逐方向提取 OR 特征，并用同一参数标准化 =====
datasets = {DE_data_12kHz, FE_data_12kHz, DE_data_48kHz};
directions = {'Orthogonal', 'Centered', 'Opposite'};
direction_features = cell(1, 3);

for dir_idx = 1:3
    direction = directions{dir_idx};
    dir_features_all = []; % 注意：不用对每段再做自身标准化
    
    for ds_idx = 1:3
        dataset = datasets{ds_idx};
        or_data = dataset(strcmp(dataset.WorkStatus, 'OR') & strcmp(dataset.MeasurementDirection, direction), :);
        if isempty(or_data)
            continue
        end
        feats_raw = cell2mat(cellfun(@(x) extractFeatures(x), or_data.acc_time, 'UniformOutput', false));
        feats_std = (feats_raw - mu_nonOR) ./ sigma_nonOR;  % 统一标准化！
        dir_features_all = [dir_features_all; feats_std];
    end
    
    if isempty(dir_features_all)
        % 若某方向在所有数据集中都不存在，设为 NaN 向量以便后续排除
        direction_features{dir_idx} = nan(1, size(nonOR_features,2));
    else
        % 取该方向在统一标准化空间下的均值向量
        direction_features{dir_idx} = mean(dir_features_all, 1);
    end
end

% ===== 3) 用马氏距离计算相似度（基于非 OR 的协方差/相关）=====
% 用标准化后的非 OR 特征的协方差矩阵
cov_matrix = cov(nonOR_features, 1); % 用总体协方差（除以 N）
% 处理奇异
cov_inv = pinv(cov_matrix);

similarity_scores = nan(1, 3);
for dir_idx = 1:3
    vec = direction_features{dir_idx};
    if any(isnan(vec))
        continue
    end
    diffv = vec - ref_feature;
    distance = sqrt(diffv * cov_inv * diffv');
    similarity_scores(dir_idx) = 1 / (1 + distance);
end

% ===== 4) 可视化（修正特征名的数量）=====
feature_names = {'RMS','Kurtosis','Peak2Peak','Mean','Std','Range','Skewness','Entropy','TotalVar'};
fig = figure('Position', [100, 100, 1000, 700]);
subplot(2,1,1);
bar(similarity_scores, 'FaceColor', [0.3, 0.6, 0.9]);
title('OR故障方向相似度分析', 'FontSize', 14);
set(gca, 'XTickLabel', directions, 'FontSize', 12);
ylabel('相似度得分', 'FontSize', 12);
grid on;

subplot(2,1,2); hold on;
plot(ref_feature, 'o-', 'LineWidth', 2, 'MarkerSize', 8, 'DisplayName', '非OR参考');
for dir_idx = 1:3
    if any(isnan(direction_features{dir_idx})), continue; end
    plot(direction_features{dir_idx}, 's-', 'LineWidth', 1.5, 'MarkerSize', 6, ...
        'DisplayName', [directions{dir_idx} '方向']);
end
title('特征分布对比（统一标准化）', 'FontSize', 14);
set(gca, 'XTick', 1:length(feature_names), 'XTickLabel', feature_names, 'FontSize', 10);
xlabel('特征', 'FontSize', 12);
ylabel('标准化值', 'FontSize', 12);
legend('Location', 'best'); grid on; hold off;

% ===== 5) 选择最相似方向并据此过滤 =====
[~, best_idx] = max(similarity_scores);
best_direction = directions{best_idx};
fprintf('\n改进分析结果：\n');
fprintf('Orthogonal方向相似度: %.4f\n', similarity_scores(1));
fprintf('Centered方向相似度: %.4f\n', similarity_scores(2));
fprintf('Opposite方向相似度: %.4f\n', similarity_scores(3));
fprintf('\n选择最相似的方向: %s (相似度: %.4f)\n', best_direction, similarity_scores(best_idx));

saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'OR监测方向相似性.svg'));
saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'OR监测方向相似性.fig'));


% 6. 过滤数据保留最佳方向
datasets_to_process = {DE_data_12kHz, FE_data_12kHz, DE_data_48kHz};
processed_datasets = cell(1, 3);

for i = 1:3
    dataset = datasets_to_process{i};
    
    % 识别OR故障样本
    isOR = strcmp(dataset.WorkStatus, 'OR');
    
    if any(isOR)
        % 保留最佳方向或非OR样本
        keep_idx = (~isOR) | (isOR & strcmp(dataset.MeasurementDirection, best_direction));
        processed_datasets{i} = dataset(keep_idx, :);
    else
        processed_datasets{i} = dataset;
    end
end

% 保存处理后的数据集
DE_data_12kHz_clean = processed_datasets{1};
FE_data_12kHz_clean = processed_datasets{2};
DE_data_48kHz_clean = processed_datasets{3};
Normal_data_48kHz_clean = Normal_data_48kHz;

% 保存处理后的数据
save('DE_data_12kHz_clean.mat', 'DE_data_12kHz_clean', '-v7.3');
save('FE_data_12kHz_clean.mat', 'FE_data_12kHz_clean', '-v7.3');
save('DE_data_48kHz_clean.mat', 'DE_data_48kHz_clean', '-v7.3');
save('Normal_data_48kHz_clean.mat', 'Normal_data_48kHz_clean', '-v7.3');

% 统计处理后的数据量
fprintf('\n处理后数据量统计:\n');
fprintf('12kHz DE数据: %d个样本\n', height(DE_data_12kHz_clean));
fprintf('12kHz FE数据: %d个样本\n', height(FE_data_12kHz_clean));
fprintf('48kHz DE数据: %d个样本\n', height(DE_data_48kHz_clean));
fprintf('48kHz 正常数据: %d个样本\n', height(Normal_data_48kHz_clean));