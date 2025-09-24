%% 高速列车轴承智能故障诊断 - 问题3求解
% 目标域数据特征提取
clear;
clc; % 版权所有:B站北辰single，请勿抄袭盗用
close all;

% 设置随机种子，确保结果可重复
rng(42);

load('问题3结果/problem3_all_data.mat')

%% 设置结果目录
resultDir = '问题3结果';
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

%% 特征规范化和特征选择 % 版权所有:B站北辰single，请勿抄袭盗用
fprintf('开始特征规范化和选择...\n');

% 对特征进行规范化
normalizedTargetFeatures = normalize(targetFeatures);

% 选择与问题1相同的特征子集
selectedTargetFeatures = normalizedTargetFeatures(:, selectedFeatureIndices); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

fprintf('特征提取完成，共提取%d个样本，每个样本%d个特征\n', ...
        size(targetFeatures, 1), size(targetFeatures, 2));
fprintf('特征选择后，保留%d个特征\n', size(selectedTargetFeatures, 2));

%% 统计分析
fprintf('统计各个文件的分段数量：\n'); % 版权所有:B站北辰single，请勿抄袭盗用
uniqueFiles = unique(targetFileNames);
for i = 1:length(uniqueFiles)
    fileCount = sum(strcmp(targetFileNames, uniqueFiles{i}));
    fprintf('文件 %s: %d 个分段\n', uniqueFiles{i}, fileCount);
end

%% 保存目标域特征
targetFeatureData = struct();
targetFeatureData.features = targetFeatures; % 版权所有:B站北辰single，请勿抄袭盗用
targetFeatureData.normalizedFeatures = normalizedTargetFeatures;
targetFeatureData.selectedFeatures = selectedTargetFeatures;
targetFeatureData.selectedFeatureIndices = selectedFeatureIndices;
targetFeatureData.fileNames = targetFileNames;
targetFeatureData.signalInfo = targetSignalInfo;
targetFeatureData.bearingParams = struct('numBalls', numBalls, ...
                                        'ballDiameter', ballDiameter, ...
                                        'pitchDiameter', pitchDiameter, ... % 版权所有:B站北辰single，请勿抄袭盗用
                                        'contactAngle', contactAngle);
targetFeatureData.featureFreqs = struct('fr', fr, ...
                                      'BPFO', BPFO, ...
                                      'BPFI', BPFI, ...
                                      'BSF', BSF, ...
                                      'FTF', FTF); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

save(fullfile(resultDir, '问题3_目标域特征数据.mat'), 'targetFeatureData');

% % 创建特征表格
% targetFeatureTable = array2table(targetFeatures);
% % 添加文件名列
% targetFeatureTable.FileName = targetFileNames';
% % 添加分段索引 % B站北辰single原创开发，侵权必究
% segmentIndices = cellfun(@(x) x.SegmentIndex, targetSignalInfo)';
% targetFeatureTable.SegmentIndex = segmentIndices;
% % 添加采样率信息
% originalSamplingFreqs = cellfun(@(x) x.OriginalSamplingFreq, targetSignalInfo)';
% actualSamplingFreqs = cellfun(@(x) x.ActualSamplingFreq, targetSignalInfo)';
% targetFeatureTable.OriginalSamplingFreq = originalSamplingFreqs;
% targetFeatureTable.ActualSamplingFreq = actualSamplingFreqs;
%  % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% % 保存特征表格
% writetable(targetFeatureTable, fullfile(resultDir, '问题3_目标域特征表格.xlsx'));

fprintf('目标域特征提取和分析完成！结果已保存至%s目录\n', resultDir);
save ./问题3结果/problem3_all_data.mat
%% 辅助函数定义
 % 代码作者:北辰single，B站同名
% 时域特征提取函数
function features = extractTimeFeatures(signal)
    % 1. 均值
    mean_val = mean(signal);
    
    % 2. 均方根值
    rms_val = rms(signal);
    
    % 3. 标准差
    std_val = std(signal); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    % 4. 峭度
    kurtosis_val = kurtosis(signal);
    
    % 5. 偏度
    skewness_val = skewness(signal);
    
    % 6. 峰值
    peak_val = max(abs(signal)); % 版权所有:B站北辰single，请勿抄袭盗用
    
    % 7. 峰值因子（峰值/均方根值）
    crest_factor = peak_val / rms_val;
    
    % 8. 裕度因子（峰值/平均绝对值）
    clearance_factor = peak_val / mean(abs(signal));
    
    % 9. 波形因子（均方根值/平均绝对值）
    shape_factor = rms_val / mean(abs(signal));
     % 北辰single独家开发，转载请注明出处
    % 10. 脉冲因子（峰值/平均绝对值）
    impulse_factor = peak_val / mean(abs(signal));
    
    % 11. 方差
    variance_val = var(signal);
    
    % 12. 均方值 % B站北辰single原创开发，侵权必究
    mean_square = mean(signal.^2);
    
    % 13. 绝对平均值
    abs_mean = mean(abs(signal));
    
    % 14. 最大值与最小值之差
    range_val = max(signal) - min(signal);
    
    % 合并所有特征 % B站北辰single原创开发，侵权必究
    features = [mean_val, rms_val, std_val, kurtosis_val, skewness_val, ...
                peak_val, crest_factor, clearance_factor, shape_factor, ...
                impulse_factor, variance_val, mean_square, abs_mean, range_val];
end

% 频域特征提取函数
function features = extractFreqFeatures(signal, samplingFreq, fr, BPFO, BPFI, BSF, FTF, numBands)
    % 计算FFT
    N = length(signal); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    df = samplingFreq / N;
    f = (0:N/2-1) * df;
    Y = fft(signal) / N;
    Y = Y(1:N/2);
    P = 2*abs(Y);
     % 版权所有:B站北辰single，请勿抄袭盗用
    % 计算频谱特征
    % 1. 频谱均值
    mean_freq = mean(P);
    
    % 2. 频谱方差
    var_freq = var(P);
    
    % 3. 频谱偏度 % 北辰single独家开发，转载请注明出处
    skew_freq = skewness(P);
    
    % 4. 频谱峭度
    kurt_freq = kurtosis(P);
    
    % 5. 频谱峰值
    peak_freq = max(P); % 版权所有:B站北辰single，请勿抄袭盗用
    
    % 6. 频谱重心
    centroid_freq = sum(f .* P) / sum(P);
    
    % 7. 频谱标准差
    std_freq = std(P);
    
    % 8. 频谱中位数
    median_freq = median(P); % B站北辰single原创开发，侵权必究
    
    % 频带能量特征
    % 将频谱划分为多个频带，计算每个频带的能量占比
    bandEnergy = zeros(1, numBands);
    bandWidth = floor(length(f) / numBands);
    
    for i = 1:numBands
        startIdx = (i-1) * bandWidth + 1;
        endIdx = min(i * bandWidth, length(f));
        bandEnergy(i) = sum(P(startIdx:endIdx).^2) / sum(P.^2); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    end
    
    % 计算故障特征频率附近的能量
    % 转频
    fr_idx = round(fr / df) + 1;
    if fr_idx > length(P)
        fr_energy = 0;
    else % 北辰single独家开发，转载请注明出处
        fr_energy = sum(P(max(1, fr_idx-2):min(length(P), fr_idx+2)).^2) / sum(P.^2);
    end
    
    % 外圈故障频率
    bpfo_idx = round(BPFO / df) + 1;
    if bpfo_idx > length(P)
        bpfo_energy = 0;
    else % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        bpfo_energy = sum(P(max(1, bpfo_idx-2):min(length(P), bpfo_idx+2)).^2) / sum(P.^2);
    end
    
    % 内圈故障频率
    bpfi_idx = round(BPFI / df) + 1;
    if bpfi_idx > length(P)
        bpfi_energy = 0;
    else
        bpfi_energy = sum(P(max(1, bpfi_idx-2):min(length(P), bpfi_idx+2)).^2) / sum(P.^2); % B站北辰single原创开发，侵权必究
    end
    
    % 滚动体故障频率
    bsf_idx = round(BSF / df) + 1;
    if bsf_idx > length(P)
        bsf_energy = 0; % B站北辰single原创开发，侵权必究
    else
        bsf_energy = sum(P(max(1, bsf_idx-2):min(length(P), bsf_idx+2)).^2) / sum(P.^2);
    end
    
    % 保持架故障频率
    ftf_idx = round(FTF / df) + 1; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    if ftf_idx > length(P)
        ftf_energy = 0;
    else
        ftf_energy = sum(P(max(1, ftf_idx-2):min(length(P), ftf_idx+2)).^2) / sum(P.^2);
    end
    
    % 故障频率的归一化能量比
    fault_energy_ratio = [bpfo_energy/fr_energy, bpfi_energy/fr_energy, bsf_energy/fr_energy, ftf_energy/fr_energy];
     % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    % 合并所有特征
    features = [mean_freq, var_freq, skew_freq, kurt_freq, peak_freq, ...
                centroid_freq, std_freq, median_freq, bandEnergy, ...
                fr_energy, bpfo_energy, bpfi_energy, bsf_energy, ftf_energy, ...
                fault_energy_ratio];
end

% 时频域特征提取函数
function features = extractTimeFreqFeatures(signal, waveletName, level) % 版权所有:B站北辰single，请勿抄袭盗用
    % 小波分解
    [c, l] = wavedec(signal, level, waveletName);
    
    % 提取各层小波系数
    approx = appcoef(c, l, waveletName, level);
    details = cell(level, 1);
    for i = 1:level
        details{i} = detcoef(c, l, i);
    end % B站北辰single原创开发，侵权必究
    
    % 计算各层能量
    E_approx = sum(approx.^2);
    E_details = zeros(1, level);
    for i = 1:level
        E_details(i) = sum(details{i}.^2);
    end
    
    % 计算总能量 % 代码作者:北辰single，B站同名
    E_total = E_approx + sum(E_details);
    
    % 计算归一化能量
    norm_E_approx = E_approx / E_total;
    norm_E_details = E_details / E_total;
    
    % 计算小波熵
    P_approx = E_approx / E_total; % B站北辰single原创开发，侵权必究
    P_details = E_details / E_total;
    
    % 避免log(0)
    P_approx = max(P_approx, eps);
    P_details = max(P_details, eps);
     % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    entropy = -P_approx * log2(P_approx);
    for i = 1:level
        entropy = entropy - P_details(i) * log2(P_details(i));
    end
    
    % 合并所有特征
    features = [norm_E_approx, norm_E_details, entropy];
end