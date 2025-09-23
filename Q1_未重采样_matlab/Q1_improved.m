clc; clear; close all;

%% 轴承故障诊断 - 问题一改进版本
% 实现数据筛选、预处理、特征提取和选择的完整管线
% 基于机理先导的特征工程方法

%% 1. 数据筛选与对齐 (A)
fprintf('============= 1. 数据筛选与对齐 =============\n');

% 1.1 定义要分析的数据集
datasets = {
    {'12kHz_DE_data', 12000}
    {'12kHz_FE_data', 12000}
    {'48kHz_DE_data', 48000}
    {'48kHz_FE_data', 48000}
};

% 加载所有数据集
allFormattedData = cell(length(datasets), 1);
for d = 1:length(datasets)
    datasetName = datasets{d}{1};
    samplingRate = datasets{d}{2};

    basePath = sprintf('..\Q1_未重采样_matlab\%s', datasetName);
    matFileName = sprintf('%s.mat', datasetName);

    fprintf('处理数据集: %s (采样率: %d Hz)\n', datasetName, samplingRate);

    if ~exist(matFileName, 'file')
        fprintf('  正在整理原始数据...\n');
        formattedData = myFormat(basePath);
        % 添加数据集标识和采样率信息
        formattedData.DatasetName = repmat({datasetName}, height(formattedData), 1);
        formattedData.SamplingRate = repmat(samplingRate, height(formattedData), 1);
        save(matFileName, 'formattedData', '-v7.3');
    else
        fprintf('  加载已整理的数据...\n');
        load(matFileName);
        % 确保有数据集标识
        if ~any(strcmp(formattedData.Properties.VariableNames, 'DatasetName'))
            formattedData.DatasetName = repmat({datasetName}, height(formattedData), 1);
            formattedData.SamplingRate = repmat(samplingRate, height(formattedData), 1);
        end
    end

    allFormattedData{d} = formattedData;
    fprintf('  数据量: %d 条\n', height(formattedData));
end

% 合并所有数据集
fprintf('合并所有数据集...\n');

% 首先统一所有数据集的变量结构
allVarNames = {};
for d = 1:length(allFormattedData)
    varNames = allFormattedData{d}.Properties.VariableNames;
    allVarNames = union(allVarNames, varNames, 'stable');
end

% 为每个数据集添加缺失的变量列
for d = 1:length(allFormattedData)
    currentVars = allFormattedData{d}.Properties.VariableNames;
    missingVars = setdiff(allVarNames, currentVars);

    % 添加缺失的变量列，用空cell填充
    for v = 1:length(missingVars)
        varName = missingVars{v};
        numRows = height(allFormattedData{d});
        allFormattedData{d}.(varName) = cell(numRows, 1);
    end

    % 重新排序变量以保持一致性
    allFormattedData{d} = allFormattedData{d}(:, allVarNames);
end

% 现在可以安全合并
combinedData = allFormattedData{1};
for d = 2:length(allFormattedData)
    combinedData = [combinedData; allFormattedData{d}];
end
fprintf('合并后总数据量: %d 条\n', height(combinedData));

% 1.2 通道优先级：DE/FE > BA
priorityChannels = {'DE_time', 'FE_time', 'BA_time'};
availableChannels = intersect(priorityChannels, combinedData.Properties.VariableNames);
fprintf('可用高优先级通道: %s\n', strjoin(availableChannels, ', '));

% 1.3 工况筛选：根据RPM和载荷进行筛选
targetRPM = [1797, 1772, 1750, 1730]; % 目标转速范围
targetLoad = [0, 1, 2, 3]; % 目标载荷范围

% 筛选符合条件的数据
validIdx = false(height(combinedData), 1);
for i = 1:height(combinedData)
  rpm = combinedData.RPM(i);
  load = combinedData.LoadHorsepower(i);
  if any(abs(rpm - targetRPM) < 50) && ismember(load, targetLoad)
    validIdx(i) = true;
  end
end

filteredData = combinedData(validIdx, :);
fprintf('筛选后数据量: %d -> %d 条\n', height(combinedData), height(filteredData));

% 显示各数据集的分布情况
fprintf('\n各数据集筛选后分布:\n');
datasetNames = unique(filteredData.DatasetName);
for d = 1:length(datasetNames)
    datasetName = datasetNames{d};
    count = sum(strcmp(filteredData.DatasetName, datasetName));
    fprintf('  %s: %d 条\n', datasetName, count);
end

%% 2. 预处理管线 (B)
fprintf('\n============= 2. 预处理管线 =============\n');

% 2.1 窗口化参数（根据采样率自适应）
windowLength = 1.5; % 窗口长度(秒)
overlap = 0.5; % 重叠比例

% 2.2 轴承参数 (假设典型值，实际应根据具体轴承规格)
ballDiameter = 0.331; % 滚动体直径 (inch)
pitchDiameter = 2.815; % 节圆直径 (inch)
contactAngle = 0; % 接触角 (度)
numBalls = 8; % 滚动体数量

% 预处理后的数据存储
processedFeatures = table();
rowCount = 1;

%% 3. 机理先导的特征提取 (C)
fprintf('\n============= 3. 机理先导特征提取 =============\n');

for i = 1:height(filteredData)
  fprintf('处理第 %d/%d 条数据...\n', i, height(filteredData));

  % 获取当前数据的采样率
  fs = filteredData.SamplingRate(i);
  windowSamples = round(windowLength * fs);
  stepSamples = round(windowSamples * (1 - overlap));

  % 获取信号数据
  signalData = [];
  channelUsed = '';
  for ch = 1:length(availableChannels)
    if ~isempty(filteredData{i, availableChannels{ch}}{1})
      signalData = filteredData{i, availableChannels{ch}}{1};
      channelUsed = availableChannels{ch};
      break;
    end
  end

  if isempty(signalData)
    continue;
  end

  % 获取RPM和载荷信息
  rpm = filteredData.RPM(i);
  loadHP = filteredData.LoadHorsepower(i);
  datasetName = filteredData.DatasetName{i};

  % 计算特征频率
  rotatingFreq = rpm / 60; % 转频 Hz
  [BPFO, BPFI, BSF, FTF] = calculateBearingFreqs(rotatingFreq, ballDiameter, ...
    pitchDiameter, contactAngle, numBalls);

  % 窗口化处理
  numWindows = floor((length(signalData) - windowSamples) / stepSamples) + 1;
  
  for w = 1:numWindows
    startIdx = (w-1) * stepSamples + 1;
    endIdx = startIdx + windowSamples - 1;
    
    if endIdx > length(signalData)
      break;
    end
    
    windowData = signalData(startIdx:endIdx);
    
    % 预处理：去均值、标准化
    windowData = windowData - mean(windowData);
    windowData = windowData / std(windowData);
    
    % 带通滤波 (基于转频的10倍频程)
    lowFreq = rotatingFreq * 0.5;
    highFreq = min(rotatingFreq * 100, fs/2 - 1000);
    windowData = bandpassFilter(windowData, fs, lowFreq, highFreq);
    
    % 提取特征
    featureStruct = extractAllFeatures(windowData, fs, BPFO, BPFI, BSF, FTF, rotatingFreq);
    
    % 安全地将结构体转换为表格
    features = table();
    featureNames = fieldnames(featureStruct);
    for fn = 1:length(featureNames)
      features.(featureNames{fn}) = featureStruct.(featureNames{fn});
    end
    
    % 添加元信息
    features.WorkStatus = {filteredData.WorkStatus{i}};
    features.FaultSize = {filteredData.FaultSize{i}};
    features.Channel = {channelUsed};
    features.RPM = rpm;
    features.LoadHP = loadHP;
    features.WindowID = w;
    features.DatasetName = {datasetName};
    features.SamplingRate = fs;
    
    % 存储特征
    if rowCount == 1
      processedFeatures = features;
    else
      processedFeatures = [processedFeatures; features];
    end
    rowCount = rowCount + 1;
  end
end

fprintf('特征提取完成，总窗口数: %d\n', height(processedFeatures));

%% 4. 特征选择与稳健性评估 (D)
fprintf('\n============= 4. 特征选择与稳健性评估 =============\n');

% 4.1 特征标准化
featureNames = processedFeatures.Properties.VariableNames;
excludeCols = {'WorkStatus', 'FaultSize', 'Channel', 'RPM', 'LoadHP', 'WindowID', 'DatasetName', 'SamplingRate'};
numericFeatureNames = setdiff(featureNames, excludeCols);

% 标准化数值特征
featureMatrix = table2array(processedFeatures(:, numericFeatureNames));
featureMatrix = normalize(featureMatrix, 'zscore');

% 4.2 方差阈值特征选择
varianceThreshold = 0.01;
featureVariances = var(featureMatrix, 0, 1);
highVarianceIdx = featureVariances > varianceThreshold;
selectedFeatures = numericFeatureNames(highVarianceIdx);

fprintf('方差阈值筛选: %d -> %d 特征\n', length(numericFeatureNames), length(selectedFeatures));

% 4.3 相关性分析
selectedMatrix = featureMatrix(:, highVarianceIdx);
correlationMatrix = corr(selectedMatrix);

% 移除高相关特征
correlationThreshold = 0.95;
[finalFeatureIdx] = removeHighlyCorrelatedFeatures(correlationMatrix, correlationThreshold);
finalFeatureNames = selectedFeatures(finalFeatureIdx);
finalMatrix = selectedMatrix(:, finalFeatureIdx);

fprintf('相关性筛选: %d -> %d 特征\n', length(selectedFeatures), length(finalFeatureNames));

% 4.4 保存结果
finalResults = table();
finalResults.WorkStatus = processedFeatures.WorkStatus;
finalResults.FaultSize = processedFeatures.FaultSize;
finalResults.Channel = processedFeatures.Channel;
finalResults.RPM = processedFeatures.RPM;
finalResults.LoadHP = processedFeatures.LoadHP;
finalResults.DatasetName = processedFeatures.DatasetName;
finalResults.SamplingRate = processedFeatures.SamplingRate;

for i = 1:length(finalFeatureNames)
  finalResults.(finalFeatureNames{i}) = finalMatrix(:, i);
end

% 保存处理结果
save('Q1_processed_features_all_datasets.mat', 'finalResults', 'finalFeatureNames', 'processedFeatures', 'datasets', '-v7.3');

fprintf('\n============= 处理完成 =============\n');
fprintf('最终特征数量: %d\n', length(finalFeatureNames));
fprintf('最终样本数量: %d\n', height(finalResults));

% 显示各数据集的最终分布
fprintf('\n各数据集最终样本分布:\n');
datasetNames = unique(finalResults.DatasetName);
for d = 1:length(datasetNames)
    datasetName = datasetNames{d};
    count = sum(strcmp(finalResults.DatasetName, datasetName));
    fprintf('  %s: %d 个窗口\n', datasetName, count);
end

fprintf('结果已保存至: Q1_processed_features_all_datasets.mat\n');

% 显示特征重要性统计
displayFeatureSummary(finalResults, finalFeatureNames);

%% 5. 特征可视化
fprintf('\n============= 5. 特征可视化 =============\n');
generateFeatureVisualization(filteredData, finalResults, finalFeatureNames);

%% 6. 多数据集对比分析
fprintf('\n============= 6. 多数据集对比分析 =============\n');
generateDatasetComparison(finalResults, finalFeatureNames, datasets);

%% ================ 子函数定义 ================

function [BPFO, BPFI, BSF, FTF] = calculateBearingFreqs(fr, Bd, Pd, alpha, Nb)
% 计算轴承特征频率
% fr: 转频 (Hz)
% Bd: 滚动体直径
% Pd: 节圆直径
% alpha: 接触角 (弧度)
% Nb: 滚动体数量

BPFO = (Nb/2) * fr * (1 - (Bd/Pd) * cos(alpha)); % 外圈故障频率
BPFI = (Nb/2) * fr * (1 + (Bd/Pd) * cos(alpha)); % 内圈故障频率
BSF = (Pd/(2*Bd)) * fr * (1 - ((Bd/Pd) * cos(alpha))^2); % 滚动体故障频率
FTF = (fr/2) * (1 - (Bd/Pd) * cos(alpha)); % 保持架频率
end

function filteredSignal = bandpassFilter(signal, fs, lowFreq, highFreq)
% 带通滤波器
if lowFreq >= highFreq || highFreq >= fs/2
  filteredSignal = signal;
  return;
end

try
  [b, a] = butter(4, [lowFreq, highFreq]/(fs/2), 'bandpass');
  filteredSignal = filtfilt(b, a, signal);
catch
  filteredSignal = signal;
end
end

function features = extractAllFeatures(signal, fs, BPFO, BPFI, BSF, FTF, fr)
% 提取所有特征，返回结构体
features = struct();

% 1. 时域统计特征
timeFeatures = extractTimeFeatures(signal);

% 2. 频域特征
freqFeatures = extractFrequencyFeatures(signal, fs);

% 3. 包络谱特征
envelopeFeatures = extractEnvelopeFeatures(signal, fs, BPFO, BPFI, BSF, FTF, fr);

% 4. 时频特征
timeFreqFeatures = extractTimeFrequencyFeatures(signal, fs);

% 合并所有特征到一个结构体
allStructs = {timeFeatures, freqFeatures, envelopeFeatures, timeFreqFeatures};

for i = 1:length(allStructs)
  currentStruct = allStructs{i};
  fieldNames = fieldnames(currentStruct);
  for j = 1:length(fieldNames)
    features.(fieldNames{j}) = currentStruct.(fieldNames{j});
  end
end
end

function features = extractTimeFeatures(signal)
% 时域统计特征
features = struct();

features.Mean = mean(signal);
features.Std = std(signal);
features.Variance = var(signal);
features.Skewness = skewness(signal);
features.Kurtosis = kurtosis(signal);
features.RMS = rms(signal);
features.Peak = max(abs(signal));
features.PeakToPeak = peak2peak(signal);

% 形状因子
features.CrestFactor = features.Peak / features.RMS;
features.ImpulseFactor = features.Peak / mean(abs(signal));
features.MarginFactor = features.Peak / (mean(sqrt(abs(signal))))^2;
features.ShapeFactor = features.RMS / mean(abs(signal));
end

function features = extractFrequencyFeatures(signal, fs)
% 频域特征
features = struct();

N = length(signal);
fftSignal = fft(signal);
freqs = (0:N-1) * fs / N;
magnitude = abs(fftSignal(1:floor(N/2)+1));

features.MeanFreq = sum(freqs(1:length(magnitude)) .* magnitude') / sum(magnitude);
features.FreqStd = sqrt(sum(((freqs(1:length(magnitude)) - features.MeanFreq).^2) .* magnitude') / sum(magnitude));
features.SpectralCentroid = features.MeanFreq;
features.SpectralSpread = features.FreqStd;
features.SpectralSkewness = skewness(magnitude);
features.SpectralKurtosis = kurtosis(magnitude);
end

function features = extractEnvelopeFeatures(signal, fs, BPFO, BPFI, BSF, FTF, fr)
% 包络谱特征
features = struct();

% Hilbert包络
analyticSignal = hilbert(signal);
envelope = abs(analyticSignal);
envelope = envelope - mean(envelope);

% 包络谱
N = length(envelope);
envelopeFFT = fft(envelope);
freqs = (0:N-1) * fs / N;
envelopeMag = abs(envelopeFFT(1:floor(N/2)+1));

% 特征频率处的能量
tolerance = 2; % Hz容差

features.BPFO_Energy = getEnergyAtFreq(freqs, envelopeMag, BPFO, tolerance);
features.BPFI_Energy = getEnergyAtFreq(freqs, envelopeMag, BPFI, tolerance);
features.BSF_Energy = getEnergyAtFreq(freqs, envelopeMag, BSF, tolerance);
features.FTF_Energy = getEnergyAtFreq(freqs, envelopeMag, FTF, tolerance);

% 谐波能量
features.BPFO_2H = getEnergyAtFreq(freqs, envelopeMag, 2*BPFO, tolerance);
features.BPFI_2H = getEnergyAtFreq(freqs, envelopeMag, 2*BPFI, tolerance);
features.BSF_2H = getEnergyAtFreq(freqs, envelopeMag, 2*BSF, tolerance);

% 旁带特征
features.BPFO_Sideband = getSidebandEnergy(freqs, envelopeMag, BPFO, fr, tolerance);
features.BPFI_Sideband = getSidebandEnergy(freqs, envelopeMag, BPFI, fr, tolerance);
end

function energy = getEnergyAtFreq(freqs, magnitude, targetFreq, tolerance)
% 获取特定频率处的能量
if targetFreq <= 0 || targetFreq >= max(freqs)
  energy = 0;
  return;
end

idx = find(abs(freqs - targetFreq) <= tolerance);
if isempty(idx)
  energy = 0;
else
  energy = sum(magnitude(idx).^2);
end
end

function energy = getSidebandEnergy(freqs, magnitude, centerFreq, modulationFreq, tolerance)
% 计算旁带能量
leftSideband = getEnergyAtFreq(freqs, magnitude, centerFreq - modulationFreq, tolerance);
rightSideband = getEnergyAtFreq(freqs, magnitude, centerFreq + modulationFreq, tolerance);
energy = leftSideband + rightSideband;
end

function features = extractTimeFrequencyFeatures(signal, fs)
% 时频特征
features = struct();

% STFT参数
windowLength = min(1024, length(signal));
overlap = round(windowLength * 0.5);

try
  [S, F, T] = spectrogram(signal, windowLength, overlap, [], fs);
  powerSpectrum = abs(S).^2;
  
  % 时频域统计特征
  features.SpectrogramMean = mean(powerSpectrum(:));
  features.SpectrogramStd = std(powerSpectrum(:));
  features.SpectrogramMax = max(powerSpectrum(:));
  features.SpectrogramEntropy = -sum(powerSpectrum(:) .* log(powerSpectrum(:) + eps));
  
  % 频率重心随时间变化
  freqCentroid = sum(F' .* powerSpectrum) ./ sum(powerSpectrum);
  features.FreqCentroidMean = mean(freqCentroid);
  features.FreqCentroidStd = std(freqCentroid);
  
catch
  % 如果STFT失败，设置默认值
  features.SpectrogramMean = 0;
  features.SpectrogramStd = 0;
  features.SpectrogramMax = 0;
  features.SpectrogramEntropy = 0;
  features.FreqCentroidMean = 0;
  features.FreqCentroidStd = 0;
end
end

function selectedIdx = removeHighlyCorrelatedFeatures(corrMatrix, threshold)
% 移除高相关特征
n = size(corrMatrix, 1);
selectedIdx = true(n, 1);

for i = 1:n
  if ~selectedIdx(i)
    continue;
  end
  for j = i+1:n
    if selectedIdx(j) && abs(corrMatrix(i,j)) > threshold
      selectedIdx(j) = false;
    end
  end
end

selectedIdx = find(selectedIdx);
end

function displayFeatureSummary(results, featureNames)
% 显示特征摘要
fprintf('\n============= 特征重要性摘要 =============\n');

% 按故障类型分组
faultTypes = unique(results.FaultSize);

for i = 1:length(featureNames)
  featureName = featureNames{i};
  fprintf('\n特征: %s\n', featureName);
  
  for j = 1:length(faultTypes)
    faultType = faultTypes{j};
    idx = strcmp(results.FaultSize, faultType);
    values = results.(featureName)(idx);
    
    fprintf('  %s: 均值=%.4f, 标准差=%.4f\n', ...
      faultType, mean(values), std(values));
  end
end
end

function generateFeatureVisualization(rawData, processedResults, featureNames)
% 生成特征可视化
fprintf('正在生成特征可视化图像...\n');

% 创建统一输出文件夹
outputDir = 'Q1_Analysis_Results';
if ~exist(outputDir, 'dir')
  mkdir(outputDir);
end

% 1. 时频分析可视化
generateTimeFrequencyPlots(rawData, outputDir);

% 2. 特征分布可视化
generateFeatureDistributionPlots(processedResults, featureNames, outputDir);

% 3. 包络谱可视化
generateEnvelopeSpectrumPlots(rawData, outputDir);

% 4. 特征相关性热图
generateFeatureCorrelationHeatmap(processedResults, featureNames, outputDir);

% 5. 故障分离度可视化
generateFaultSeparabilityPlots(processedResults, featureNames, outputDir);

fprintf('可视化图像已保存至 %s 文件夹\n', outputDir);
end

function generateTimeFrequencyPlots(rawData, outputDir)
% 时频分析可视化
fprintf('  生成时频分析图像...\n');

faultTypes = unique(rawData.FaultSize);
availableChannels = {'DE_time', 'FE_time', 'BA_time'};

for faultIdx = 1:min(4, length(faultTypes)) % 最多显示4种故障类型
  faultType = faultTypes{faultIdx};
  
  % 找到该故障类型的数据
  idx = find(strcmp(rawData.FaultSize, faultType), 1);
  if isempty(idx)
    continue;
  end
  
  % 获取信号数据
  signalData = [];
  channelUsed = '';
  for ch = 1:length(availableChannels)
    if ~isempty(rawData{idx, availableChannels{ch}}{1})
      signalData = rawData{idx, availableChannels{ch}}{1};
      channelUsed = availableChannels{ch};
      break;
    end
  end
  
  if isempty(signalData)
    continue;
  end
  
  % 取信号的一部分进行分析（避免计算量过大）
  % 从原始数据中获取采样率
  fs = rawData.SamplingRate(idx);
  maxSamples = min(length(signalData), fs * 2); % 最多2秒
  signal = signalData(1:maxSamples);
  
  % 创建时频图
  figure('Position', [100, 100, 1200, 800]);
  
  % 子图1: 时域波形
  subplot(2, 3, 1);
  t = (0:length(signal)-1) / fs;
  plot(t, signal);
  title(sprintf('时域波形 - %s (%s)', faultType, channelUsed));
  xlabel('时间 (s)');
  ylabel('幅值');
  grid on;
  
  % 子图2: 频谱
  subplot(2, 3, 2);
  N = length(signal);
  f = (0:N-1) * fs / N;
  Y = fft(signal);
  magnitude = abs(Y(1:floor(N/2)+1));
  f_plot = f(1:length(magnitude));
  
  semilogx(f_plot, 20*log10(magnitude));
  title('频谱');
  xlabel('频率 (Hz)');
  ylabel('幅值 (dB)');
  grid on;
  xlim([1, fs/2]);
  
  % 子图3: 短时傅里叶变换(STFT)
  subplot(2, 3, [3, 6]);
  windowLength = min(1024, length(signal));
  overlap = round(windowLength * 0.75);
  nfft = 2^nextpow2(windowLength);
  
  [S, F, T] = spectrogram(signal, windowLength, overlap, nfft, fs);
  surf(T, F, 10*log10(abs(S)), 'EdgeColor', 'none');
  view(2);
  title('时频谱图 (STFT)');
  xlabel('时间 (s)');
  ylabel('频率 (Hz)');
  colorbar;
  colormap('jet');
  caxis([max(max(10*log10(abs(S))))-60, max(max(10*log10(abs(S))))]);
  
  % 子图4: 包络时域
  subplot(2, 3, 4);
  envelope = abs(hilbert(signal));
  plot(t, envelope);
  title('包络时域');
  xlabel('时间 (s)');
  ylabel('包络幅值');
  grid on;
  
  % 子图5: 包络谱
  subplot(2, 3, 5);
  envelope_detrend = envelope - mean(envelope);
  N_env = length(envelope_detrend);
  f_env = (0:N_env-1) * fs / N_env;
  Y_env = fft(envelope_detrend);
  mag_env = abs(Y_env(1:floor(N_env/2)+1));
  f_env_plot = f_env(1:length(mag_env));
  
  semilogy(f_env_plot(1:min(end, round(length(f_env_plot)/10))), ...
    mag_env(1:min(end, round(length(mag_env)/10))));
  title('包络谱');
  xlabel('频率 (Hz)');
  ylabel('包络幅值');
  grid on;
  
  % 保存图像
  saveas(gcf, sprintf('%s/时频分析_%s.png', outputDir, faultType));
  close(gcf);
end
end

function generateFeatureDistributionPlots(results, featureNames, outputDir)
% 特征分布可视化
fprintf('  生成特征分布图像...\n');

faultTypes = unique(results.FaultSize);
colors = lines(length(faultTypes));

% 选择前12个最重要的特征进行可视化
numFeaturesToPlot = min(12, length(featureNames));

figure('Position', [100, 100, 1500, 1000]);

for i = 1:numFeaturesToPlot
  subplot(3, 4, i);
  featureName = featureNames{i};
  
  hold on;
  for j = 1:length(faultTypes)
    faultType = faultTypes{j};
    idx = strcmp(results.FaultSize, faultType);
    values = results.(featureName)(idx);
    
    histogram(values, 20, 'FaceColor', colors(j,:), 'FaceAlpha', 0.7, ...
      'DisplayName', faultType);
  end
  
  title(featureName, 'Interpreter', 'none');
  xlabel('特征值');
  ylabel('频次');
  legend('Location', 'best');
  grid on;
end

sgtitle('特征分布直方图');
saveas(gcf, sprintf('%s/特征分布图.png', outputDir));
close(gcf);

% 箱线图
figure('Position', [100, 100, 1500, 800]);

for i = 1:min(8, numFeaturesToPlot)
  subplot(2, 4, i);
  featureName = featureNames{i};
  
  data = [];
  groups = [];
  for j = 1:length(faultTypes)
    faultType = faultTypes{j};
    idx = strcmp(results.FaultSize, faultType);
    values = results.(featureName)(idx);
    
    data = [data; values];
    groups = [groups; repmat({faultType}, length(values), 1)];
  end
  
  boxplot(data, groups);
  title(featureName, 'Interpreter', 'none');
  ylabel('特征值');
  xtickangle(45);
  grid on;
end

sgtitle('特征箱线图');
saveas(gcf, sprintf('%s/特征箱线图.png', outputDir));
close(gcf);
end

function generateEnvelopeSpectrumPlots(rawData, outputDir)
% 包络谱对比可视化
fprintf('  生成包络谱对比图像...\n');

faultTypes = unique(rawData.FaultSize);
availableChannels = {'DE_time', 'FE_time', 'BA_time'};

% 计算轴承特征频率 (使用典型值)
rpm = 1797; % 使用一个典型转速
fr = rpm / 60;
ballDiameter = 0.331;
pitchDiameter = 2.815;
contactAngle = 0;
numBalls = 8;

[BPFO, BPFI, BSF, FTF] = calculateBearingFreqs(fr, ballDiameter, ...
  pitchDiameter, contactAngle, numBalls);

figure('Position', [100, 100, 1500, 1000]);

for faultIdx = 1:min(4, length(faultTypes))
  faultType = faultTypes{faultIdx};
  
  % 找到该故障类型的数据
  idx = find(strcmp(rawData.FaultSize, faultType), 1);
  if isempty(idx)
    continue;
  end
  
  % 获取信号数据
  signalData = [];
  for ch = 1:length(availableChannels)
    if ~isempty(rawData{idx, availableChannels{ch}}{1})
      signalData = rawData{idx, availableChannels{ch}}{1};
      break;
    end
  end
  
  if isempty(signalData)
    continue;
  end
  
  % 获取采样率并计算包络谱
  fs = rawData.SamplingRate(idx);
  maxSamples = min(length(signalData), fs * 2);
  signal = signalData(1:maxSamples);
  
  % 包络解调
  envelope = abs(hilbert(signal));
  envelope = envelope - mean(envelope);
  
  % 包络谱
  N = length(envelope);
  f = (0:N-1) * fs / N;
  Y = fft(envelope);
  magnitude = abs(Y(1:floor(N/2)+1));
  f_plot = f(1:length(magnitude));
  
  % 绘制包络谱
  subplot(2, 2, faultIdx);
  semilogy(f_plot(1:min(end, round(length(f_plot)/20))), ...
    magnitude(1:min(end, round(length(magnitude)/20))));
  
  % 标记特征频率
  hold on;
  ylim_vals = ylim;
  plot([BPFO BPFO], ylim_vals, 'r--', 'LineWidth', 2, 'DisplayName', 'BPFO');
  plot([BPFI BPFI], ylim_vals, 'g--', 'LineWidth', 2, 'DisplayName', 'BPFI');
  plot([BSF BSF], ylim_vals, 'b--', 'LineWidth', 2, 'DisplayName', 'BSF');
  plot([FTF FTF], ylim_vals, 'm--', 'LineWidth', 2, 'DisplayName', 'FTF');
  
  title(sprintf('包络谱 - %s', faultType));
  xlabel('频率 (Hz)');
  ylabel('包络幅值');
  legend('Location', 'best');
  grid on;
  xlim([0, 500]); % 关注低频部分
end

sgtitle('包络谱对比分析');
saveas(gcf, sprintf('%s/包络谱对比.png', outputDir));
close(gcf);
end

function generateFeatureCorrelationHeatmap(results, featureNames, outputDir)
% 特征相关性热图
fprintf('  生成特征相关性热图...\n');

% 提取数值特征矩阵
featureMatrix = table2array(results(:, featureNames));

% 计算相关性矩阵
corrMatrix = corr(featureMatrix, 'Rows', 'complete');

% 绘制热图
figure('Position', [100, 100, 1000, 800]);
imagesc(corrMatrix);
colormap(createRedBlueColormap()); % 使用自定义红蓝色彩映射
colorbar;
caxis([-1, 1]);

% 设置标签
set(gca, 'XTick', 1:length(featureNames));
set(gca, 'YTick', 1:length(featureNames));
set(gca, 'XTickLabel', featureNames);
set(gca, 'YTickLabel', featureNames);
xtickangle(45);

title('特征相关性热图');

% 添加数值标注（仅对小矩阵）
if length(featureNames) <= 20
  for i = 1:length(featureNames)
    for j = 1:length(featureNames)
      text(j, i, sprintf('%.2f', corrMatrix(i,j)), ...
        'HorizontalAlignment', 'center', 'Color', 'k');
    end
  end
end

saveas(gcf, sprintf('%s/特征相关性热图.png', outputDir));
close(gcf);
end

function generateFaultSeparabilityPlots(results, featureNames, outputDir)
% 故障分离度可视化
fprintf('  生成故障分离度图像...\n');

faultTypes = unique(results.FaultSize);

if length(featureNames) >= 2
  % 使用前两个主要特征进行2D散点图
  feature1 = featureNames{1};
  feature2 = featureNames{2};
  
  figure('Position', [100, 100, 800, 600]);
  colors = lines(length(faultTypes));
  
  hold on;
  for i = 1:length(faultTypes)
    faultType = faultTypes{i};
    idx = strcmp(results.FaultSize, faultType);
    
    x = results.(feature1)(idx);
    y = results.(feature2)(idx);
    
    scatter(x, y, 50, colors(i,:), 'filled', 'DisplayName', faultType);
  end
  
  xlabel(feature1, 'Interpreter', 'none');
  ylabel(feature2, 'Interpreter', 'none');
  title('故障类型分离度 - 2D散点图');
  legend('Location', 'best');
  grid on;
  
  saveas(gcf, sprintf('%s/故障分离度_2D散点图.png', outputDir));
  close(gcf);
end

% PCA降维可视化
if length(featureNames) >= 3
  featureMatrix = table2array(results(:, featureNames));
  
  % 标准化
  featureMatrix = normalize(featureMatrix, 'zscore');
  
  % PCA
  [coeff, score, latent] = pca(featureMatrix);
  
  % 2D PCA图
  figure('Position', [100, 100, 1200, 500]);
  
  subplot(1, 2, 1);
  colors = lines(length(faultTypes));
  hold on;
  
  for i = 1:length(faultTypes)
    faultType = faultTypes{i};
    idx = strcmp(results.FaultSize, faultType);
    
    scatter(score(idx, 1), score(idx, 2), 50, colors(i,:), 'filled', ...
      'DisplayName', faultType);
  end
  
  xlabel(sprintf('PC1 (%.1f%%)', latent(1)/sum(latent)*100));
  ylabel(sprintf('PC2 (%.1f%%)', latent(2)/sum(latent)*100));
  title('PCA降维 - 前两个主成分');
  legend('Location', 'best');
  grid on;
  
  % 方差贡献图
  subplot(1, 2, 2);
  explained = latent / sum(latent) * 100;
  pareto(explained(1:min(10, length(explained))));
  title('主成分方差贡献率');
  xlabel('主成分');
  ylabel('方差贡献率 (%)');
  
  saveas(gcf, sprintf('%s/PCA降维分析.png', outputDir));
  close(gcf);
end
end

function cmap = createRedBlueColormap()
% 创建红蓝色彩映射
n = 256;
r = [ones(n/2,1); linspace(1,0,n/2)'];
g = [linspace(0,1,n/2)'; linspace(1,0,n/2)'];
b = [linspace(0,1,n/2)'; ones(n/2,1)];
cmap = [r, g, b];
end

function generateDatasetComparison(results, featureNames, datasets)
% 生成多数据集对比分析
fprintf('正在生成多数据集对比分析...\n');

% 使用统一输出文件夹
outputDir = 'Q1_Analysis_Results';

% 1. 数据集分布对比
generateDatasetDistribution(results, outputDir);

% 2. 特征在不同数据集间的分布对比
generateFeatureDistributionByDataset(results, featureNames, outputDir);

% 3. 采样率影响分析
generateSamplingRateAnalysis(results, featureNames, outputDir);

% 4. 通道对比分析
generateChannelComparison(results, featureNames, outputDir);

fprintf('多数据集对比分析完成，结果保存在 %s 文件夹\n', outputDir);
end

function generateDatasetDistribution(results, outputDir)
% 数据集分布统计
fprintf('  生成数据集分布统计...\n');

datasetNames = unique(results.DatasetName);
faultTypes = unique(results.FaultSize);

% 创建分布矩阵
distMatrix = zeros(length(datasetNames), length(faultTypes));
for i = 1:length(datasetNames)
    for j = 1:length(faultTypes)
        count = sum(strcmp(results.DatasetName, datasetNames{i}) & ...
                   strcmp(results.FaultSize, faultTypes{j}));
        distMatrix(i, j) = count;
    end
end

% 绘制热图
figure('Position', [100, 100, 800, 600]);
imagesc(distMatrix);
colormap('hot');
colorbar;

% 设置标签
set(gca, 'XTick', 1:length(faultTypes));
set(gca, 'YTick', 1:length(datasetNames));
set(gca, 'XTickLabel', faultTypes);
set(gca, 'YTickLabel', datasetNames);
xtickangle(45);

title('各数据集故障类型分布');
xlabel('故障类型');
ylabel('数据集');

% 添加数值标注
for i = 1:length(datasetNames)
    for j = 1:length(faultTypes)
        text(j, i, sprintf('%d', distMatrix(i,j)), ...
             'HorizontalAlignment', 'center', 'Color', 'white', 'FontWeight', 'bold');
    end
end

saveas(gcf, sprintf('%s/数据集分布统计.png', outputDir));
close(gcf);
end

function generateFeatureDistributionByDataset(results, featureNames, outputDir)
% 特征在不同数据集间的分布对比
fprintf('  生成特征跨数据集分布对比...\n');

datasetNames = unique(results.DatasetName);
numFeaturesToPlot = min(8, length(featureNames));

figure('Position', [100, 100, 1500, 1000]);

for i = 1:numFeaturesToPlot
    subplot(2, 4, i);
    featureName = featureNames{i};

    data = [];
    groups = [];

    for j = 1:length(datasetNames)
        datasetName = datasetNames{j};
        idx = strcmp(results.DatasetName, datasetName);
        values = results.(featureName)(idx);

        data = [data; values];
        groups = [groups; repmat({datasetName}, length(values), 1)];
    end

    boxplot(data, groups);
    title(featureName, 'Interpreter', 'none');
    ylabel('特征值');
    xtickangle(45);
    grid on;
end

sgtitle('特征在不同数据集间的分布对比');
saveas(gcf, sprintf('%s/特征跨数据集分布.png', outputDir));
close(gcf);
end

function generateSamplingRateAnalysis(results, featureNames, outputDir)
% 采样率影响分析
fprintf('  生成采样率影响分析...\n');

samplingRates = unique(results.SamplingRate);
numFeaturesToPlot = min(6, length(featureNames));

figure('Position', [100, 100, 1200, 800]);

for i = 1:numFeaturesToPlot
    subplot(2, 3, i);
    featureName = featureNames{i};

    hold on;
    colors = lines(length(samplingRates));

    for j = 1:length(samplingRates)
        fs = samplingRates(j);
        idx = results.SamplingRate == fs;
        values = results.(featureName)(idx);

        histogram(values, 20, 'FaceColor', colors(j,:), 'FaceAlpha', 0.7, ...
                 'DisplayName', sprintf('%d Hz', fs));
    end

    title(featureName, 'Interpreter', 'none');
    xlabel('特征值');
    ylabel('频次');
    legend('Location', 'best');
    grid on;
end

sgtitle('采样率对特征分布的影响');
saveas(gcf, sprintf('%s/采样率影响分析.png', outputDir));
close(gcf);
end

function generateChannelComparison(results, featureNames, outputDir)
% 通道对比分析
fprintf('  生成通道对比分析...\n');

channels = unique(results.Channel);
faultTypes = unique(results.FaultSize);

if length(featureNames) >= 2
    feature1 = featureNames{1};
    feature2 = featureNames{2};

    figure('Position', [100, 100, 1500, 600]);

    for i = 1:length(channels)
        subplot(1, length(channels), i);
        channelName = channels{i};

        hold on;
        colors = lines(length(faultTypes));

        for j = 1:length(faultTypes)
            faultType = faultTypes{j};
            idx = strcmp(results.Channel, channelName) & strcmp(results.FaultSize, faultType);

            if sum(idx) > 0
                x = results.(feature1)(idx);
                y = results.(feature2)(idx);

                scatter(x, y, 50, colors(j,:), 'filled', 'DisplayName', faultType);
            end
        end

        title(sprintf('通道: %s', channelName));
        xlabel(feature1, 'Interpreter', 'none');
        ylabel(feature2, 'Interpreter', 'none');
        legend('Location', 'best');
        grid on;
    end

    sgtitle('不同通道的故障分离效果对比');
    saveas(gcf, sprintf('%s/通道对比分析.png', outputDir));
    close(gcf);
end
end

function formattedData = myFormat(basePath)
% 原始数据格式化函数（保持原有功能）
% [此处保持原Q1_1.m中的myFormat函数代码不变]

% 获取所有一级子文件夹（工作状态）
workStatusDirs = dir(basePath);
workStatusDirs = workStatusDirs([workStatusDirs.isdir]);
workStatusDirs = workStatusDirs(~ismember({workStatusDirs.name}, {'.','..'}));

% 初始化主表格
formattedData = table();
fileCount = 1;

% 定义元数据列
reservedCols = {'WorkStatus','MeasurementDirection','FaultSize','LoadHorsepower','RPM','FileName'};

% 收集所有变量名
allVarNames = containers.Map();
fprintf('扫描变量名...\n');
for i = 1:length(workStatusDirs)
  workStatusName = workStatusDirs(i).name;
  workStatusPath = fullfile(basePath, workStatusName);
  
  % 检查是否是OR文件夹（需要特殊处理）
  isORFolder = strcmpi(workStatusName, 'OR');
  
  if isORFolder
    % OR文件夹结构：工作状态 -> 测量方向 -> 故障尺寸 -> .mat文件
    measurementDirs = dir(workStatusPath);
    measurementDirs = measurementDirs([measurementDirs.isdir]);
    measurementDirs = measurementDirs(~ismember({measurementDirs.name},{'.','..'}));
    
    for j = 1:length(measurementDirs)
      measurementName = measurementDirs(j).name;
      measurementPath = fullfile(workStatusPath, measurementName);
      
      faultSizeDirs = dir(measurementPath);
      faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
      faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
      
      for k = 1:length(faultSizeDirs)
        faultSizePath = fullfile(measurementPath, faultSizeDirs(k).name);
        matFiles = dir(fullfile(faultSizePath, '*.mat'));
        
        for m = 1:length(matFiles)
          filePath = fullfile(faultSizePath, matFiles(m).name);
          try
            varInfo = whos('-file', filePath);
            for v = 1:length(varInfo)
              varName = varInfo(v).name;
              cleanVarName = regexprep(varName, '^X\d+_?', '');
              if ~isempty(cleanVarName) && ...
                  ~ismember(cleanVarName, reservedCols) && ...
                  ~isKey(allVarNames, cleanVarName)
                allVarNames(cleanVarName) = true;
              end
            end
          catch ME
            warning('文件扫描失败: %s\n错误信息:%s', filePath, ME.message);
          end
        end
      end
    end
  else
    % 普通文件夹结构：工作状态 -> 故障尺寸 -> .mat文件
    faultSizeDirs = dir(workStatusPath);
    faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
    faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
    
    for j = 1:length(faultSizeDirs)
      faultSizePath = fullfile(workStatusPath, faultSizeDirs(j).name);
      matFiles = dir(fullfile(faultSizePath, '*.mat'));
      
      for k = 1:length(matFiles)
        filePath = fullfile(faultSizePath, matFiles(k).name);
        try
          varInfo = whos('-file', filePath);
          for v = 1:length(varInfo)
            varName = varInfo(v).name;
            cleanVarName = regexprep(varName, '^X\d+_?', '');
            if ~isempty(cleanVarName) && ...
                ~ismember(cleanVarName, reservedCols) && ...
                ~isKey(allVarNames, cleanVarName)
              allVarNames(cleanVarName) = true;
            end
          end
        catch ME
          warning('文件扫描失败: %s\n错误信息:%s', filePath, ME.message);
        end
      end
    end
  end
end

cleanVarNames = keys(allVarNames);
dataVarNames  = setdiff(cleanVarNames, reservedCols, 'stable');
fprintf('发现 %d 个唯一数据列\n', length(dataVarNames));

% 第二遍：加载数据
fprintf('开始加载数据...\n');
for i = 1:length(workStatusDirs)
  workStatusName = workStatusDirs(i).name;
  workStatusPath = fullfile(basePath, workStatusName);
  
  % 检查是否是OR文件夹（需要特殊处理）
  isORFolder = strcmpi(workStatusName, 'OR');
  
  if isORFolder
    % OR文件夹结构：工作状态 -> 测量方向 -> 故障尺寸 -> .mat文件
    measurementDirs = dir(workStatusPath);
    measurementDirs = measurementDirs([measurementDirs.isdir]);
    measurementDirs = measurementDirs(~ismember({measurementDirs.name},{'.','..'}));
    
    for j = 1:length(measurementDirs)
      measurementName = measurementDirs(j).name;
      measurementPath = fullfile(workStatusPath, measurementName);
      
      faultSizeDirs = dir(measurementPath);
      faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
      faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
      
      for k = 1:length(faultSizeDirs)
        faultSizeName = faultSizeDirs(k).name;
        faultSizePath = fullfile(measurementPath, faultSizeName);
        matFiles = dir(fullfile(faultSizePath, '*.mat'));
        
        for m = 1:length(matFiles)
          fileName = matFiles(m).name;
          filePath = fullfile(faultSizePath, fileName);
          
          [loadHorsepower, rpmFromFile] = parseFileName(fileName);
          
          % 初始化行
          currentRow = table();
          currentRow.WorkStatus = {workStatusName};
          currentRow.MeasurementDirection = {measurementName};
          currentRow.FaultSize = {faultSizeName};
          currentRow.LoadHorsepower = loadHorsepower;
          currentRow.RPM = rpmFromFile;
          currentRow.FileName = {fileName};
          
          for v = 1:length(dataVarNames)
            currentRow.(dataVarNames{v}) = {[]};
          end
          
          try
            matData = load(filePath);
            varNames = fieldnames(matData);
            
            for v = 1:length(varNames)
              varName = varNames{v};
              cleanVarName = regexprep(varName, '^X\d+_?', '');
              
              if strcmpi(cleanVarName, 'RPM')
                matRPM = matData.(varName);
                if currentRow.RPM ~= 0
                  fprintf('注意: RPM覆盖风险 (%s)\n', filePath);
                end
                currentRow.RPM = matRPM;
              elseif ismember(cleanVarName, dataVarNames)
                currentRow.(cleanVarName) = {matData.(varName)};
              end
            end
            
            if isempty(formattedData)
              formattedData = currentRow;
            else
              formattedData = [formattedData; currentRow];
            end
            
            fileCount = fileCount + 1;
          catch ME
            warning('文件加载失败:%s\n错误信息:%s', filePath, ME.message);
          end
        end
      end
    end
  else
    % 普通文件夹结构处理（类似上面的逻辑）
    faultSizeDirs = dir(workStatusPath);
    faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
    faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
    
    for j = 1:length(faultSizeDirs)
      faultSizeName = faultSizeDirs(j).name;
      faultSizePath = fullfile(workStatusPath, faultSizeName);
      matFiles = dir(fullfile(faultSizePath, '*.mat'));
      
      for k = 1:length(matFiles)
        fileName = matFiles(k).name;
        filePath = fullfile(faultSizePath, fileName);
        
        [loadHorsepower, rpmFromFile] = parseFileName(fileName);
        
        currentRow = table();
        currentRow.WorkStatus = {workStatusName};
        currentRow.MeasurementDirection = {'N/A'};
        currentRow.FaultSize = {faultSizeName};
        currentRow.LoadHorsepower = loadHorsepower;
        currentRow.RPM = rpmFromFile;
        currentRow.FileName = {fileName};
        
        for v = 1:length(dataVarNames)
          currentRow.(dataVarNames{v}) = {[]};
        end
        
        try
          matData = load(filePath);
          varNames = fieldnames(matData);
          
          for v = 1:length(varNames)
            varName = varNames{v};
            cleanVarName = regexprep(varName, '^X\d+_?', '');
            
            if strcmpi(cleanVarName, 'RPM')
              matRPM = matData.(varName);
              if currentRow.RPM ~= 0
                fprintf('注意: RPM覆盖风险 (%s)\n', filePath);
              end
              currentRow.RPM = matRPM;
            elseif ismember(cleanVarName, dataVarNames)
              currentRow.(cleanVarName) = {matData.(varName)};
            end
          end
          
          if isempty(formattedData)
            formattedData = currentRow;
          else
            formattedData = [formattedData; currentRow];
          end
          
          fileCount = fileCount + 1;
        catch ME
          warning('文件加载失败:%s\n错误信息:%s', filePath, ME.message);
        end
      end
    end
  end
end

fprintf('数据整理完成，总样本数: %d\n', height(formattedData));
end

function [loadHorsepower, rpm] = parseFileName(fileName)
[~, nameWithoutExt, ~] = fileparts(fileName);
loadHorsepower = 0;
rpm = 0;

% 尝试匹配RPM值
rpmToken = regexp(nameWithoutExt, '(?i)\(?(\d+)\s*rpm\)?', 'tokens', 'once');
if ~isempty(rpmToken)
  rpm = str2double(rpmToken{1});
end

% 尝试匹配马力值
hpToken = regexp(nameWithoutExt, '_(\d+)', 'tokens', 'once');
if ~isempty(hpToken)
  loadHorsepower = str2double(hpToken{1});
end
end