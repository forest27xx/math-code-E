%% 高速列车轴承智能故障诊断 - 问题3求解
% 目标域数据特征提取
clear;
clc; % 版权所有:B站北辰single，请勿抄袭盗用
close all;

% 设置随机种子，确保结果可重复
rng(42);

%% 参数设置
% 数据路径和结果保存路径
targetDataDir = './目标域数据集/';  % 目标域数据所在文件夹 % 版权所有:B站北辰single，请勿抄袭盗用
resultDir = './问题3结果/';
if ~exist(resultDir, 'dir')
    mkdir(resultDir);
end

% 创建图像保存目录 % 版权所有:B站北辰single，请勿抄袭盗用
figDir = fullfile(resultDir, '图像/');
if ~exist(figDir, 'dir')
    mkdir(figDir);
end

% 数据分段参数
segmentLength = 4096;  % 信号分段长度，与问题1保持一致
overlapRatio = 0.5;    % 分段重叠率 % 代码作者:北辰single，B站同名
overlap = floor(segmentLength * overlapRatio);

% 小波降噪参数
waveletName = 'db4';   % 小波基函数
decompositionLevel = 4;  % 分解层数

% 特征提取参数 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
numTimeFeatures = 14;     % 时域特征数量
numFreqBands = 10;        % 频带数量
numWaveletFeatures = 5;   % 小波特征数量

% 目标域轴承参数 (基于问题描述)
numBalls = 8;             % 滚动体数量
ballDiameter = 7.940;     % 滚动体直径(mm)
pitchDiameter = 39.040;   % 轴承节径(mm)
contactAngle = 0;         % 接触角(rad) % 版权所有:B站北辰single，请勿抄袭盗用

% 目标域数据转速和采样频率 
targetRPM = 600;          % 目标域轴承转速约600rpm
targetSamplingFreq = 32768;  % 采样频率32768Hz
targetSamplingFreq_downsampled = 12000;  % 降采样后的目标采样频率，与问题1保持一致

% 计算轴承故障特征频率
fr = targetRPM / 60;      % 转频(Hz) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 外圈故障特征频率
BPFO = (numBalls/2) * fr * (1 - (ballDiameter*cos(contactAngle))/pitchDiameter);

% 内圈故障特征频率
BPFI = (numBalls/2) * fr * (1 + (ballDiameter*cos(contactAngle))/pitchDiameter);

% 滚动体故障特征频率
BSF = (pitchDiameter/ballDiameter) * fr * (1 - ((ballDiameter*cos(contactAngle))/pitchDiameter)^2); % 北辰single独家开发，转载请注明出处

% 保持架故障特征频率
FTF = (1/2) * fr * (1 - (ballDiameter*cos(contactAngle))/pitchDiameter);

fprintf('目标域轴承特征频率:\n');
fprintf('转频(fr): %.2f Hz\n', fr);
fprintf('外圈故障频率(BPFO): %.2f Hz\n', BPFO);
fprintf('内圈故障频率(BPFI): %.2f Hz\n', BPFI);
fprintf('滚动体故障频率(BSF): %.2f Hz\n', BSF);
fprintf('保持架故障频率(FTF): %.2f Hz\n', FTF); % 版权所有:B站北辰single，请勿抄袭盗用

%% 加载问题1中训练好的特征选择模型
fprintf('加载问题1特征数据...\n');
try
    load('./问题1结果/问题1_特征数据.mat', 'featureData');
    fprintf('成功加载问题1特征数据\n');
catch
    error('无法加载问题1_特征数据.mat文件，请确保文件存在且格式正确'); % 版权所有:B站北辰single，请勿抄袭盗用
end

% 获取问题1中选择的特征索引
selectedFeatureIndices = featureData.selectedFeatureIndices;

%% 读取目标域数据文件
fprintf('开始读取目标域数据...\n'); % B站北辰single原创开发，侵权必究

% 目标域数据文件名（A.mat到P.mat）
targetFiles = {'A.mat', 'B.mat', 'C.mat', 'D.mat', 'E.mat', 'F.mat', 'G.mat', 'H.mat', ...
               'I.mat', 'J.mat', 'K.mat', 'L.mat', 'M.mat', 'N.mat', 'O.mat', 'P.mat'};

% 初始化特征和文件信息
targetFeatures = []; % B站北辰single原创开发，侵权必究
targetFileNames = {};
targetSignalInfo = {};

% 使用waitbar显示处理进度
h = waitbar(0, '正在处理目标域数据...');

% 处理每个目标域数据文件
for i = 1:length(targetFiles)
    % 更新进度条
    waitbar(i/length(targetFiles), h, sprintf('正在处理数据 %d/%d: %s', i, length(targetFiles), targetFiles{i})); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    % 构建完整文件路径
    filePath = fullfile(targetDataDir, targetFiles{i});
    
    % 加载数据文件
    try
        matData = load(filePath);
         % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 获取变量名
        varName = targetFiles{i}(1:end-4);  % 去掉.mat后缀
        
        % 检查变量是否存在
        if ~isfield(matData, varName)
            fprintf('警告：文件%s中未找到变量%s\n', targetFiles{i}, varName);
            continue; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        end
        
        % 获取信号数据
        signal = matData.(varName);
        
        % 确保信号是列向量
        if size(signal, 2) > size(signal, 1)
            signal = signal'; % 代码作者:北辰single，B站同名
        end
        
        % 处理采样率 - 从32kHz降采样至12kHz
        % 计算降采样系数
        downsample_factor = round(targetSamplingFreq / targetSamplingFreq_downsampled); % 32768 / 12000 ≈ 2.73 ≈ 3
        signal = signal(1:downsample_factor:end);
        actual_samplingFreq = targetSamplingFreq / downsample_factor; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        fprintf('将%s的采样率从%dHz降至%.2fHz (降采样系数: %d)\n', ...
                varName, targetSamplingFreq, actual_samplingFreq, downsample_factor);
        
        % 绘制原始信号
        figure('visible', 'off'); % 北辰single独家开发，转载请注明出处
        t = (0:length(signal)-1) / actual_samplingFreq;
        plot(t, signal);
        title(sprintf('目标域数据 %s 原始信号', varName), 'FontSize', 12);
        xlabel('时间 (秒)', 'FontSize', 10);
        ylabel('幅值', 'FontSize', 10);
        grid on;
        saveas(gcf, fullfile(figDir, sprintf('问题3_原始信号_%s.png', varName)));
        print(fullfile(figDir, sprintf('问题3_原始信号_%s.png', varName)), '-dpng', '-r300'); % 代码作者:北辰single，B站同名
        close;
        
        % 小波降噪 - 与问题1保持一致的参数
        denoisedSignal = wdenoise(signal, decompositionLevel, ...
                                'Wavelet', waveletName, ...
                                'DenoisingMethod', 'Bayes', ...
                                'ThresholdRule', 'Hard', ...
                                'NoiseEstimate', 'LevelDependent');
         % B站北辰single原创开发，侵权必究
        % 绘制降噪后信号与原始信号对比
        figure('visible', 'off');
        subplot(2,1,1);
        plot(t(1:min(length(t), 20000)), signal(1:min(length(signal), 20000)));
        title(sprintf('目标域数据 %s 原始信号(局部)', varName), 'FontSize', 12);
        xlabel('时间 (秒)', 'FontSize', 10);
        ylabel('幅值', 'FontSize', 10);
        grid on; % 版权所有:B站北辰single，请勿抄袭盗用
        
        subplot(2,1,2);
        plot(t(1:min(length(t), 20000)), denoisedSignal(1:min(length(denoisedSignal), 20000)));
        title(sprintf('目标域数据 %s 降噪后信号(局部)', varName), 'FontSize', 12);
        xlabel('时间 (秒)', 'FontSize', 10);
        ylabel('幅值', 'FontSize', 10);
        grid on;
        
        saveas(gcf, fullfile(figDir, sprintf('问题3_降噪信号对比_%s.png', varName)));
        print(fullfile(figDir, sprintf('问题3_降噪信号对比_%s.png', varName)), '-dpng', '-r300'); % 代码作者:北辰single，B站同名
        close;
        
        % 信号分段 - 与问题1保持一致的分段长度和重叠率
        numSegments = floor((length(denoisedSignal) - overlap) / (segmentLength - overlap));
        segments = zeros(segmentLength, numSegments);
        
        for j = 1:numSegments
            startIdx = (j-1) * (segmentLength - overlap) + 1; % 版权所有:B站北辰single，请勿抄袭盗用
            endIdx = startIdx + segmentLength - 1;
            
            if endIdx <= length(denoisedSignal)
                segment = denoisedSignal(startIdx:endIdx);
                % 归一化处理
                segment = (segment - mean(segment)) / std(segment);
                segments(:, j) = segment; % 北辰single独家开发，转载请注明出处
            end
        end
        
        % 对每个分段提取特征 - 使用与问题1相同的特征提取函数
        for j = 1:numSegments
            segment = segments(:, j);
            
            % 时域特征提取
            timeFeatures = extractTimeFeatures(segment);
             % 版权所有:B站北辰single，请勿抄袭盗用
            % 频域特征提取
            freqFeatures = extractFreqFeatures(segment, actual_samplingFreq, fr, BPFO, BPFI, BSF, FTF, numFreqBands);
            
            % 时频域特征提取
            timeFreqFeatures = extractTimeFreqFeatures(segment, waveletName, decompositionLevel);
             % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            % 合并特征
            combinedFeatures = [timeFeatures, freqFeatures, timeFreqFeatures];
            
            % 添加到特征矩阵
            targetFeatures = [targetFeatures; combinedFeatures];
            
            % 记录文件名和信号信息
            targetFileNames{end+1} = varName;
            targetSignalInfo{end+1} = struct('FileName', varName, ...
                                           'OriginalSamplingFreq', targetSamplingFreq, ... % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                                           'ActualSamplingFreq', actual_samplingFreq, ...
                                           'RPM', targetRPM, ...
                                           'SegmentIndex', j);
        end
        
        % 对第一个分段进行特征可视化
        if numSegments > 0 % 北辰single独家开发，转载请注明出处
            % FFT频谱分析
            segment = segments(:, 1);
            N = length(segment);
            df = actual_samplingFreq / N;
            f = (0:N/2-1) * df;
            Y = fft(segment) / N; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            Y = Y(1:N/2);
            
            % 绘制FFT频谱
            figure('visible', 'off');
            plot(f, 2*abs(Y));
            title(sprintf('目标域数据 %s FFT频谱', varName), 'FontSize', 12);
            xlabel('频率 (Hz)', 'FontSize', 10);
            ylabel('幅值', 'FontSize', 10); % 北辰single独家开发，转载请注明出处
            grid on;
            
            % 添加故障特征频率标记
            hold on;
            
            % 标记转频 % 代码作者:北辰single，B站同名
            stem(fr, 0.05, 'r', 'LineWidth', 2);
            text(fr, 0.055, 'fr', 'Color', 'r', 'FontSize', 8);
            
            % 标记外圈故障特征频率
            stem(BPFO, 0.05, 'g', 'LineWidth', 2);
            text(BPFO, 0.055, 'BPFO', 'Color', 'g', 'FontSize', 8); % B站北辰single原创开发，侵权必究
            
            % 标记内圈故障特征频率
            stem(BPFI, 0.05, 'b', 'LineWidth', 2);
            text(BPFI, 0.055, 'BPFI', 'Color', 'b', 'FontSize', 8);
            
            % 标记滚动体故障特征频率
            stem(BSF, 0.05, 'm', 'LineWidth', 2);
            text(BSF, 0.055, 'BSF', 'Color', 'm', 'FontSize', 8);
            
            % 标记保持架故障特征频率 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            stem(FTF, 0.05, 'c', 'LineWidth', 2);
            text(FTF, 0.055, 'FTF', 'Color', 'c', 'FontSize', 8);
            
            % 缩放x轴以更好地显示特征频率
            xlim([0, max([fr, BPFO, BPFI, BSF, FTF]) * 5]);
            
            saveas(gcf, fullfile(figDir, sprintf('问题3_FFT频谱_%s.png', varName))); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            print(fullfile(figDir, sprintf('问题3_FFT频谱_%s.png', varName)), '-dpng', '-r300');
            close;
            
            % 小波分解
            [c, l] = wavedec(segment, decompositionLevel, waveletName);
            
            % 重构各层信号
            a4 = wrcoef('a', c, l, waveletName, decompositionLevel); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            d1 = wrcoef('d', c, l, waveletName, 1);
            d2 = wrcoef('d', c, l, waveletName, 2);
            d3 = wrcoef('d', c, l, waveletName, 3);
            d4 = wrcoef('d', c, l, waveletName, 4);
            
            % 绘制小波分解结果 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            figure('visible', 'off');
            
            subplot(6, 1, 1);
            plot(segment);
            title(sprintf('目标域数据 %s 原始信号分段', varName), 'FontSize', 12);
             % 代码作者:北辰single，B站同名
            subplot(6, 1, 2);
            plot(a4);
            title('近似系数 a4', 'FontSize', 10);
            
            subplot(6, 1, 3);
            plot(d4);
            title('细节系数 d4', 'FontSize', 10);
            
            subplot(6, 1, 4);
            plot(d3); % 代码作者:北辰single，B站同名
            title('细节系数 d3', 'FontSize', 10);
            
            subplot(6, 1, 5);
            plot(d2);
            title('细节系数 d2', 'FontSize', 10);
            
            subplot(6, 1, 6);
            plot(d1); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            title('细节系数 d1', 'FontSize', 10);
            
            saveas(gcf, fullfile(figDir, sprintf('问题3_小波分解_%s.png', varName)));
            print(fullfile(figDir, sprintf('问题3_小波分解_%s.png', varName)), '-dpng', '-r300');
            close;
        end % 北辰single独家开发，转载请注明出处
        
    catch ME
        fprintf('处理文件%s时出错: %s\n', targetFiles{i}, ME.message);
    end
end

% 关闭进度条
close(h);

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