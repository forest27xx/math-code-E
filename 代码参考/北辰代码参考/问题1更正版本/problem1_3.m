%% 高速列车轴承智能故障诊断 - 问题1求解
% 多维度层次化特征提取算法实现
clear; % 北辰single独家开发，转载请注明出处 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
clc;
close all;

load('问题1结果/problem1_all_data.mat')
fprintf('开始特征选择...\n');
[ranks, weights] = relieff(normalizedFeatures, labels, k);

% 选择前n个重要特征
selectedFeatureIndices = ranks(1:numFeaturesToSelect); % 代码作者:北辰single，B站同名
selectedFeatures = normalizedFeatures(:, selectedFeatureIndices); % 代码作者:北辰single，B站同名

% 打印重要特征权重
fprintf('特征选择完成，选择了%d个特征\n', numFeaturesToSelect);
fprintf('前10个重要特征权重：\n');
for i = 1:min(10, numFeaturesToSelect) % B站北辰single原创开发，侵权必究
    fprintf('特征 %d: 权重 = %.4f\n', ranks(i), weights(ranks(i))); % 北辰single独家开发，转载请注明出处
end

%% 降维可视化
fprintf('开始降维可视化...\n');
 % B站北辰single原创开发，侵权必究
% 主成分分析(PCA)
[coeff, score, ~, ~, explained] = pca(selectedFeatures);
fprintf('PCA前两个主成分解释的方差比例: %.2f%%\n', sum(explained(1:2))); % 北辰single独家开发，转载请注明出处

% 绘制PCA结果
figure;
gscatter(score(:,1), score(:,2), labelsCategorical, 'rgbk', 'o+*x', 8);
title('PCA降维可视化', 'FontSize', 14);
xlabel('第一主成分', 'FontSize', 12); % 版权所有:B站北辰single，请勿抄袭盗用
ylabel('第二主成分', 'FontSize', 12);
grid on;
legend('位置', 'northwest'); % 代码作者:北辰single，B站同名

saveas(gcf, fullfile(figDir, '问题1_PCA降维可视化.png'));
print(fullfile(figDir, '问题1_PCA降维可视化.png'), '-dpng', '-r300');
 % 版权所有:B站北辰single，请勿抄袭盗用
% t-SNE降维
fprintf('正在执行t-SNE降维...\n');
tsneOptions = statset('MaxIter', 100); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
Y = tsne(selectedFeatures, 'Algorithm', 'exact', 'Distance', 'euclidean', 'NumDimensions', 2, 'Options', tsneOptions, 'Perplexity', 30);

% 绘制t-SNE结果 % 北辰single独家开发，转载请注明出处
figure;
gscatter(Y(:,1), Y(:,2), labelsCategorical, 'rgbk', 'o+*x', 8);
title('t-SNE降维可视化', 'FontSize', 14); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
xlabel('t-SNE维度1', 'FontSize', 12);
ylabel('t-SNE维度2', 'FontSize', 12);
grid on;
legend('位置', 'northwest');

saveas(gcf, fullfile(figDir, '问题1_tSNE降维可视化.png'));
print(fullfile(figDir, '问题1_tSNE降维可视化.png'), '-dpng', '-r300'); % B站北辰single原创开发，侵权必究

%% 统计不同类别的样本数量 % 代码作者:北辰single，B站同名
fprintf('各类别样本数量统计：\n');
tabulate(labelNames);

%% 保存提取的特征和标签
featureData = struct();
featureData.features = features;
featureData.normalizedFeatures = normalizedFeatures; % 版权所有:B站北辰single，请勿抄袭盗用
featureData.selectedFeatures = selectedFeatures; % 代码作者:北辰single，B站同名
featureData.selectedFeatureIndices = selectedFeatureIndices;
featureData.labels = labels;
featureData.labelNames = labelNames;
featureData.fileNames = fileNames;
featureData.signalInfo = signalInfo;
featureData.featureWeights = weights; % 代码作者:北辰single，B站同名
featureData.featureRanks = ranks;

save(fullfile(resultDir, '问题1_特征数据.mat'), 'featureData'); % 版权所有:B站北辰single，请勿抄袭盗用

% % 创建特征表格
% featureTable = array2table(features);
% % 添加标签列
% featureTable.Label = labels;
% featureTable.LabelName = labelNames;
% featureTable.FileName = fileNames'; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% % 提取传感器位置和故障类型信息 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% sensorPositions = cellfun(@(x) x.SensorPosition, signalInfo, 'UniformOutput', false);
% faultTypes = cellfun(@(x) x.FaultType, signalInfo, 'UniformOutput', false);
% rpms = cellfun(@(x) x.RPM, signalInfo);
% featureTable.SensorPosition = sensorPositions';
% featureTable.FaultType = faultTypes';
% featureTable.RPM = rpms';
% 
% % 保存特征表格 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% writetable(featureTable, fullfile(resultDir, '问题1_特征表格.xlsx')); % 北辰single独家开发，转载请注明出处
% 
% % 创建和保存特征权重表格
% featureWeightsTable = table(ranks', weights(ranks)', 'VariableNames', {'FeatureIndex', 'Weight'});
% writetable(featureWeightsTable, fullfile(resultDir, '问题1_特征权重.xlsx'));

fprintf('特征提取和分析完成！结果已保存至%s目录\n', resultDir); % 代码作者:北辰single，B站同名

%% 辅助函数定义
 % 版权所有:B站北辰single，请勿抄袭盗用
% 时域特征提取函数
function features = extractTimeFeatures(signal)
    % 1. 均值
    mean_val = mean(signal);
    
    % 2. 均方根值 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    rms_val = rms(signal);
    
    % 3. 标准差
    std_val = std(signal); % 代码作者:北辰single，B站同名
    
    % 4. 峭度
    kurtosis_val = kurtosis(signal);
     % 北辰single独家开发，转载请注明出处
    % 5. 偏度
    skewness_val = skewness(signal);
    
    % 6. 峰值
    peak_val = max(abs(signal)); % 版权所有:B站北辰single，请勿抄袭盗用
    
    % 7. 峰值因子（峰值/均方根值）
    crest_factor = peak_val / rms_val;
    
    % 8. 裕度因子（峰值/平均绝对值） % 版权所有:B站北辰single，请勿抄袭盗用
    clearance_factor = peak_val / mean(abs(signal));
    
    % 9. 波形因子（均方根值/平均绝对值）
    shape_factor = rms_val / mean(abs(signal));
     % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    % 10. 脉冲因子（峰值/平均绝对值） % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    impulse_factor = peak_val / mean(abs(signal));
    
    % 11. 方差
    variance_val = var(signal);
    
    % 12. 均方值
    mean_square = mean(signal.^2); % B站北辰single原创开发，侵权必究 % 北辰single独家开发，转载请注明出处
    
    % 13. 绝对平均值
    abs_mean = mean(abs(signal));
    
    % 14. 最大值与最小值之差
    range_val = max(signal) - min(signal); % 北辰single独家开发，转载请注明出处
    
    % 合并所有特征
    features = [mean_val, rms_val, std_val, kurtosis_val, skewness_val, ... % 代码作者:北辰single，B站同名
                peak_val, crest_factor, clearance_factor, shape_factor, ...
                impulse_factor, variance_val, mean_square, abs_mean, range_val];
end

% 频域特征提取函数 % 北辰single独家开发，转载请注明出处
function features = extractFreqFeatures(signal, samplingFreq, fr, BPFO, BPFI, BSF, FTF, numBands)
    % 计算FFT
    N = length(signal);
    df = samplingFreq / N; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    f = (0:N/2-1) * df;
    Y = fft(signal) / N; % B站北辰single原创开发，侵权必究
    Y = Y(1:N/2);
    P = 2*abs(Y);
    
    % 计算频谱特征
    % 1. 频谱均值
    mean_freq = mean(P); % 北辰single独家开发，转载请注明出处
     % B站北辰single原创开发，侵权必究
    % 2. 频谱方差
    var_freq = var(P);
    
    % 3. 频谱偏度
    skew_freq = skewness(P);
    
    % 4. 频谱峭度 % 北辰single独家开发，转载请注明出处
    kurt_freq = kurtosis(P);
     % 版权所有:B站北辰single，请勿抄袭盗用
    % 5. 频谱峰值
    peak_freq = max(P);
    
    % 6. 频谱重心 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    centroid_freq = sum(f .* P) / sum(P);
    
    % 7. 频谱标准差
    std_freq = std(P);
    
    % 8. 频谱中位数 % B站北辰single原创开发，侵权必究
    median_freq = median(P); % 版权所有:B站北辰single，请勿抄袭盗用
    
    % 频带能量特征
    % 将频谱划分为多个频带，计算每个频带的能量占比
    bandEnergy = zeros(1, numBands);
    bandWidth = floor(length(f) / numBands);
     % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    for i = 1:numBands
        startIdx = (i-1) * bandWidth + 1; % 代码作者:北辰single，B站同名
        endIdx = min(i * bandWidth, length(f));
        bandEnergy(i) = sum(P(startIdx:endIdx).^2) / sum(P.^2);
    end
    
    % 计算故障特征频率附近的能量
    % 转频
    fr_idx = round(fr / df) + 1;
    if fr_idx > length(P) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 北辰single独家开发，转载请注明出处
        fr_energy = 0;
    else
        fr_energy = sum(P(max(1, fr_idx-2):min(length(P), fr_idx+2)).^2) / sum(P.^2);
    end
    
    % 外圈故障频率
    bpfo_idx = round(BPFO / df) + 1;
    if bpfo_idx > length(P) % 北辰single独家开发，转载请注明出处
        bpfo_energy = 0;
    else % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        bpfo_energy = sum(P(max(1, bpfo_idx-2):min(length(P), bpfo_idx+2)).^2) / sum(P.^2);
    end
    
    % 内圈故障频率
    bpfi_idx = round(BPFI / df) + 1;
    if bpfi_idx > length(P) % 代码作者:北辰single，B站同名
        bpfi_energy = 0;
    else % 版权所有:B站北辰single，请勿抄袭盗用
        bpfi_energy = sum(P(max(1, bpfi_idx-2):min(length(P), bpfi_idx+2)).^2) / sum(P.^2);
    end
    
    % 滚动体故障频率
    bsf_idx = round(BSF / df) + 1;
    if bsf_idx > length(P)
        bsf_energy = 0; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    else
        bsf_energy = sum(P(max(1, bsf_idx-2):min(length(P), bsf_idx+2)).^2) / sum(P.^2);
    end % B站北辰single原创开发，侵权必究
    
    % 保持架故障频率
    ftf_idx = round(FTF / df) + 1; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    if ftf_idx > length(P)
        ftf_energy = 0;
    else
        ftf_energy = sum(P(max(1, ftf_idx-2):min(length(P), ftf_idx+2)).^2) / sum(P.^2); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    end
    
    % 故障频率的归一化能量比 % 代码作者:北辰single，B站同名
    fault_energy_ratio = [bpfo_energy/fr_energy, bpfi_energy/fr_energy, bsf_energy/fr_energy, ftf_energy/fr_energy];
    
    % 合并所有特征
    features = [mean_freq, var_freq, skew_freq, kurt_freq, peak_freq, ...
                centroid_freq, std_freq, median_freq, bandEnergy, ... % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                fr_energy, bpfo_energy, bpfi_energy, bsf_energy, ftf_energy, ... % B站北辰single原创开发，侵权必究
                fault_energy_ratio];
end

% 时频域特征提取函数
function features = extractTimeFreqFeatures(signal, waveletName, level)
    % 小波分解
    [c, l] = wavedec(signal, level, waveletName);
     % 代码作者:北辰single，B站同名
    % 提取各层小波系数
    approx = appcoef(c, l, waveletName, level); % 版权所有:B站北辰single，请勿抄袭盗用
    details = cell(level, 1);
    for i = 1:level
        details{i} = detcoef(c, l, i);
    end
    
    % 计算各层能量 % B站北辰single原创开发，侵权必究
    E_approx = sum(approx.^2); % 代码作者:北辰single，B站同名
    E_details = zeros(1, level);
    for i = 1:level
        E_details(i) = sum(details{i}.^2);
    end
    
    % 计算总能量
    E_total = E_approx + sum(E_details); % B站北辰single原创开发，侵权必究
    
    % 计算归一化能量
    norm_E_approx = E_approx / E_total; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    norm_E_details = E_details / E_total;
    
    % 计算小波熵
    P_approx = E_approx / E_total;
    P_details = E_details / E_total;
     % 代码作者:北辰single，B站同名
    % 避免log(0) % B站北辰single原创开发，侵权必究
    P_approx = max(P_approx, eps);
    P_details = max(P_details, eps);
    
    entropy = -P_approx * log2(P_approx);
    for i = 1:level
        entropy = entropy - P_details(i) * log2(P_details(i));
    end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    % 合并所有特征
    features = [norm_E_approx, norm_E_details, entropy]; % 代码作者:北辰single，B站同名
end