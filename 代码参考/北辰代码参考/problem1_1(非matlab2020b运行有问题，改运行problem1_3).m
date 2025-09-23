%% 高速列车轴承智能故障诊断 - 问题1求解
% 多维度层次化特征提取算法实现
clear; % 北辰single独家开发，转载请注明出处 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
clc;
close all;

% 设置随机种子，确保结果可重复
rng(42);
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
%% 参数设置
% 数据路径和结果保存路径
rootDir = './'; % B站北辰single原创开发，侵权必究
resultDir = './问题1结果/';
if ~exist(resultDir, 'dir')
    mkdir(resultDir); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
end

% 创建图像保存目录
figDir = fullfile(resultDir, '图像/');
if ~exist(figDir, 'dir')
    mkdir(figDir);
end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 数据分段参数 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
segmentLength = 4096;  % 信号分段长度
overlapRatio = 0.5;    % 分段重叠率
overlap = floor(segmentLength * overlapRatio);

% 小波降噪参数 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
waveletName = 'db4';   % 小波基函数
decompositionLevel = 4;  % 分解层数 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 特征提取参数
numTimeFeatures = 14;     % 时域特征数量
numFreqBands = 10;        % 频带数量
numWaveletFeatures = 5;   % 小波特征数量
 % 北辰single独家开发，转载请注明出处 % B站北辰single原创开发，侵权必究
% 加载轴承参数信息
% SKF6205（驱动端）轴承参数
DE_balls = 9;             % 滚动体数量
DE_ballDiameter = 0.3126; % 滚动体直径(英寸)
DE_pitchDiameter = 1.537; % 轴承节径(英寸)

% SKF6203（风扇端）轴承参数 % 代码作者:北辰single，B站同名
FE_balls = 9;             % 滚动体数量 % 版权所有:B站北辰single，请勿抄袭盗用
FE_ballDiameter = 0.2656; % 滚动体直径(英寸)
FE_pitchDiameter = 1.122; % 轴承节径(英寸)

% 目标域数据转速 (rpm)
targetDomainRPM = 600;    % 目标域轴承转速约600rpm % 北辰single独家开发，转载请注明出处
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 读取源域数据信息
try
    dataInfo = readtable('source_domain_info.csv');
    fprintf('成功加载源域数据信息表\n');
catch
    error('无法加载source_domain_info.csv文件，请确保文件存在且格式正确');
end % 版权所有:B站北辰single，请勿抄袭盗用 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

%% 数据筛选
% 根据故障类型、传感器位置、负载等条件筛选数据
% 筛选数据策略：
% 1. 保证每种故障类型都有足够样本
% 2. 优先选择12kHz采样的数据（更接近目标域的32kHz）
% 3. 对于外圈故障，选择不同位置的样本
% 4. 确保选择的数据信号质量好，数据长度足够
 % 版权所有:B站北辰single，请勿抄袭盗用 % 版权所有:B站北辰single，请勿抄袭盗用
% 按故障类型筛选
fprintf('开始数据筛选...\n');

% 首先按故障类型分组
normal_data = dataInfo(strcmp(dataInfo.FaultType, 'N'), :);
inner_data = dataInfo(strcmp(dataInfo.FaultType, 'IR'), :); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
outer_data = dataInfo(strcmp(dataInfo.FaultType, 'OR'), :);
ball_data = dataInfo(strcmp(dataInfo.FaultType, 'B'), :);
 % 代码作者:北辰single，B站同名
% 对外圈故障，确保包含不同位置的样本
centered_outer = outer_data(strcmp(outer_data.ORPosition, 'Centered'), :);
opposite_outer = outer_data(strcmp(outer_data.ORPosition, 'Opposite'), :);
orthogonal_outer = outer_data(strcmp(outer_data.ORPosition, 'Orthogonal'), :);

% 优先选择12kHz的数据，并确保每种类型都包含不同故障尺寸和负载
selectedData = table(); % 北辰single独家开发，转载请注明出处

% 正常数据：选择全部 % 版权所有:B站北辰single，请勿抄袭盗用
selectedData = [selectedData; normal_data];

% 内圈故障：选择12kHz数据，包含不同故障尺寸和负载
inner_12k = inner_data(inner_data.SamplingFreq == 12000, :);
% 确保选取了不同故障尺寸
uniqueSizes = unique(inner_12k.FaultSize); % B站北辰single原创开发，侵权必究
for i = 1:length(uniqueSizes) % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    size_data = inner_12k(inner_12k.FaultSize==uniqueSizes(i), :);
    % 从每个尺寸中选择不同负载的数据
    uniqueLoads = unique(size_data.Load);
    for j = 1:length(uniqueLoads)
        load_data = size_data(size_data.Load == uniqueLoads(j), :); % 北辰single独家开发，转载请注明出处
        if height(load_data) > 0
            selectedData = [selectedData; load_data(1,:)];
        end % 北辰single独家开发，转载请注明出处
    end
end

% 外圈故障：从每个位置选择数据
for position_data = {centered_outer, opposite_outer, orthogonal_outer} % B站北辰single原创开发，侵权必究
    pos_data = position_data{1}; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    pos_data_12k = pos_data(pos_data.SamplingFreq == 12000, :);
    % 确保选取了不同故障尺寸
    uniqueSizes = unique(pos_data_12k.FaultSize);
    for i = 1:length(uniqueSizes)
        size_data = pos_data_12k(pos_data_12k.FaultSize==uniqueSizes(i), :);
        % 从每个尺寸中选择不同负载的数据
        uniqueLoads = unique(size_data.Load);
        for j = 1:length(uniqueLoads) % 代码作者:北辰single，B站同名
            load_data = size_data(size_data.Load == uniqueLoads(j), :);
            if height(load_data) > 0 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                selectedData = [selectedData; load_data(1,:)];
            end
        end
    end
end
 % B站北辰single原创开发，侵权必究
% 滚动体故障：选择12kHz数据，包含不同故障尺寸和负载 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
ball_12k = ball_data(ball_data.SamplingFreq == 12000, :);
% 确保选取了不同故障尺寸
uniqueSizes = unique(ball_12k.FaultSize);
for i = 1:length(uniqueSizes)
    size_data = ball_12k(ball_12k.FaultSize == uniqueSizes(i), :);
    % 从每个尺寸中选择不同负载的数据
    uniqueLoads = unique(size_data.Load);
    for j = 1:length(uniqueLoads) % B站北辰single原创开发，侵权必究
        load_data = size_data(size_data.Load == uniqueLoads(j), :); % 北辰single独家开发，转载请注明出处
        if height(load_data) > 0
            selectedData = [selectedData; load_data(1,:)];
        end
    end
end
 % 版权所有:B站北辰single，请勿抄袭盗用
% 显示筛选结果 % B站北辰single原创开发，侵权必究
fprintf('数据筛选完成，共选择%d个数据文件\n', height(selectedData));
fprintf('故障类型分布：\n');
tabulate(selectedData.FaultType);

% 保存筛选后的数据信息
writetable(selectedData, fullfile(resultDir, '问题1_筛选数据.xlsx'));
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 北辰single独家开发，转载请注明出处
%% 特征提取
fprintf('开始特征提取...\n');

% 初始化特征和标签数组
features = [];
labels = []; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
fileNames = {};
signalInfo = {};

% 使用waitbar显示处理进度 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
h = waitbar(0, '正在处理数据...');
 % 代码作者:北辰single，B站同名
% 处理每个选定的数据文件
for i = 1:height(selectedData)
    % 更新进度条
    waitbar(i/height(selectedData), h, sprintf('正在处理数据 %d/%d...', i, height(selectedData)));
    
    % 加载数据文件 % B站北辰single原创开发，侵权必究
    filePath = selectedData.FilePath{i};
    matData = load(filePath);
    
    % 获取数据信息 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    faultType = selectedData.FaultType{i};
    sensorPosition = selectedData.SensorPosition{i};
    samplingFreq = selectedData.SamplingFreq(i);
    rpm = selectedData.RPM(i); % B站北辰single原创开发，侵权必究
    
    % 提取数据编号
    dataNumber = selectedData.DataNumber{i};
    
    % 确定轴承参数
    if strcmp(sensorPosition, 'DE') % B站北辰single原创开发，侵权必究
        numBalls = DE_balls;
        ballDiameter = DE_ballDiameter;
        pitchDiameter = DE_pitchDiameter;
    else % FE % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        numBalls = FE_balls;
        ballDiameter = FE_ballDiameter;
        pitchDiameter = FE_pitchDiameter; % 版权所有:B站北辰single，请勿抄袭盗用
    end
    
    % 计算轴承故障特征频率
    fr = rpm / 60;  % 转频(Hz)
    
    % 外圈故障特征频率 % 代码作者:北辰single，B站同名
    BPFO = (numBalls/2) * fr * (1 - ballDiameter/pitchDiameter); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    % 内圈故障特征频率
    BPFI = (numBalls/2) * fr * (1 + ballDiameter/pitchDiameter);
    
    % 滚动体故障特征频率
    BSF = (pitchDiameter/ballDiameter) * fr * (1 - (ballDiameter/pitchDiameter)^2); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
     % B站北辰single原创开发，侵权必究
    % 保持架故障特征频率（基本列车频率）
    FTF = (1/2) * fr * (1 - ballDiameter/pitchDiameter);
    
    % 提取变量名
    varNames = fieldnames(matData);
    
    % 初始化变量存储
    BA_time = []; % 版权所有:B站北辰single，请勿抄袭盗用 % 版权所有:B站北辰single，请勿抄袭盗用
    DE_time = [];
    FE_time = [];
    
    % 处理每个变量
    for k = 1:length(varNames)
        varName = varNames{k}; % 版权所有:B站北辰single，请勿抄袭盗用
         % 北辰single独家开发，转载请注明出处
        % 分类存储不同类型的数据
        if contains(varName, '_BA_time')
            BA_time = matData.(varName);
        elseif contains(varName, '_DE_time')
            DE_time = matData.(varName); % 代码作者:北辰single，B站同名
        elseif contains(varName, '_FE_time')
            FE_time = matData.(varName);
        end % 北辰single独家开发，转载请注明出处
    end
    
    % 选择适当的信号 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    if strcmp(sensorPosition, 'DE') && ~isempty(DE_time)
        signal = DE_time;
        signalType = 'DE';
    elseif strcmp(sensorPosition, 'FE') && ~isempty(FE_time)
        signal = FE_time; % B站北辰single原创开发，侵权必究
        signalType = 'FE';
    elseif ~isempty(BA_time) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        signal = BA_time;
        signalType = 'BA';
    elseif ~isempty(DE_time)
        signal = DE_time;
        signalType = 'DE'; % 版权所有:B站北辰single，请勿抄袭盗用
    elseif ~isempty(FE_time) % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        signal = FE_time;
        signalType = 'FE';
    else
        fprintf('警告：文件%s中没有找到有效的信号数据\n', filePath);
        continue; % 代码作者:北辰single，B站同名
    end
     % 代码作者:北辰single，B站同名
    % 绘制原始信号
    figure('visible', 'off');
    t = (0:length(signal)-1) / samplingFreq;
    plot(t, signal); % 版权所有:B站北辰single，请勿抄袭盗用
    title(sprintf('%s-%s 原始信号', dataNumber, faultType), 'FontSize', 12);
    xlabel('时间 (秒)', 'FontSize', 10);
    ylabel('幅值', 'FontSize', 10);
    grid on;
    saveas(gcf, fullfile(figDir, sprintf('问题1_原始信号_%s_%s.png', dataNumber, faultType))); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    print(fullfile(figDir, sprintf('问题1_原始信号_%s_%s.png', dataNumber, faultType)), '-dpng', '-r300');
    close;
    
    % 小波降噪 % 北辰single独家开发，转载请注明出处
    denoisedSignal = wdenoise(signal, decompositionLevel, ...
                              'Wavelet', waveletName, ... % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                              'DenoisingMethod', 'Bayes', ...
                              'ThresholdRule', 'Hard', ...
                              'NoiseEstimate', 'LevelDependent');
    
    % 绘制降噪后信号与原始信号对比
    figure('visible', 'off'); % B站北辰single原创开发，侵权必究
    subplot(2,1,1); % B站北辰single原创开发，侵权必究
    plot(t(1:min(length(t), 20000)), signal(1:min(length(signal), 20000)));
    title(sprintf('%s-%s 原始信号(局部)', dataNumber, faultType), 'FontSize', 12);
    xlabel('时间 (秒)', 'FontSize', 10);
    ylabel('幅值', 'FontSize', 10);
    grid on;
    
    subplot(2,1,2); % B站北辰single原创开发，侵权必究
    plot(t(1:min(length(t), 20000)), denoisedSignal(1:min(length(denoisedSignal), 20000)));
    title(sprintf('%s-%s 降噪后信号(局部)', dataNumber, faultType), 'FontSize', 12);
    xlabel('时间 (秒)', 'FontSize', 10); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    ylabel('幅值', 'FontSize', 10);
    grid on;
    
    saveas(gcf, fullfile(figDir, sprintf('问题1_降噪信号对比_%s_%s.png', dataNumber, faultType)));
    print(fullfile(figDir, sprintf('问题1_降噪信号对比_%s_%s.png', dataNumber, faultType)), '-dpng', '-r300'); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    close;
     % B站北辰single原创开发，侵权必究
    % 信号分段
    numSegments = floor((length(denoisedSignal) - overlap) / (segmentLength - overlap));
    segments = zeros(segmentLength, numSegments);
    
    for j = 1:numSegments
        startIdx = (j-1) * (segmentLength - overlap) + 1;
        endIdx = startIdx + segmentLength - 1; % B站北辰single原创开发，侵权必究
         % B站北辰single原创开发，侵权必究
        if endIdx <= length(denoisedSignal)
            segment = denoisedSignal(startIdx:endIdx);
            % 归一化处理
            segment = (segment - mean(segment)) / std(segment);
            segments(:, j) = segment;
        end
    end
    
    % 对每个分段提取特征 % 代码作者:北辰single，B站同名
    for j = 1:numSegments % 版权所有:B站北辰single，请勿抄袭盗用
        segment = segments(:, j);
        
        % 时域特征提取
        timeFeatures = extractTimeFeatures(segment);
        
        % 频域特征提取 % B站北辰single原创开发，侵权必究
        freqFeatures = extractFreqFeatures(segment, samplingFreq, fr, BPFO, BPFI, BSF, FTF, numFreqBands);
        
        % 时频域特征提取
        timeFreqFeatures = extractTimeFreqFeatures(segment, waveletName, decompositionLevel); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        % 合并特征
        combinedFeatures = [timeFeatures, freqFeatures, timeFreqFeatures];
        
        % 添加到特征矩阵 % 代码作者:北辰single，B站同名
        features = [features; combinedFeatures];
        
        % 添加标签 (数值形式)
        if strcmp(faultType, 'N')
            label = 0;  % 正常 % B站北辰single原创开发，侵权必究
        elseif strcmp(faultType, 'IR') % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            label = 1;  % 内圈故障
        elseif strcmp(faultType, 'OR')
            label = 2;  % 外圈故障
        elseif strcmp(faultType, 'B')
            label = 3;  % 滚动体故障
        else
            label = NaN;  % 未知 % B站北辰single原创开发，侵权必究
        end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        labels = [labels; label];
        
        % 记录文件名和信号信息
        fileNames{end+1} = dataNumber;
        signalInfo{end+1} = struct('FaultType', faultType, ...
                                   'SensorPosition', sensorPosition, ...
                                   'SamplingFreq', samplingFreq, ...
                                   'RPM', rpm, ... % B站北辰single原创开发，侵权必究 % 北辰single独家开发，转载请注明出处
                                   'SegmentIndex', j, ...
                                   'SignalType', signalType);
    end
    
    % 对第一个分段进行特征可视化
    if numSegments > 0
        % FFT频谱分析 % B站北辰single原创开发，侵权必究
        segment = segments(:, 1);
        N = length(segment); % B站北辰single原创开发，侵权必究
        df = samplingFreq / N;
        f = (0:N/2-1) * df;
        Y = fft(segment) / N;
        Y = Y(1:N/2);
         % 版权所有:B站北辰single，请勿抄袭盗用
        % 绘制FFT频谱 % 北辰single独家开发，转载请注明出处
        figure('visible', 'off');
        plot(f, 2*abs(Y));
        title(sprintf('%s-%s FFT频谱', dataNumber, faultType), 'FontSize', 12);
        xlabel('频率 (Hz)', 'FontSize', 10);
        ylabel('幅值', 'FontSize', 10);
        grid on;
        
        % 添加故障特征频率标记 % 版权所有:B站北辰single，请勿抄袭盗用
        hold on; % B站北辰single原创开发，侵权必究
        
        % 标记转频
        stem(fr, 0.05, 'r', 'LineWidth', 2);
        text(fr, 0.055, 'fr', 'Color', 'r', 'FontSize', 8);
         % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 标记外圈故障特征频率
        stem(BPFO, 0.05, 'g', 'LineWidth', 2); % 版权所有:B站北辰single，请勿抄袭盗用
        text(BPFO, 0.055, 'BPFO', 'Color', 'g', 'FontSize', 8);
        
        % 标记内圈故障特征频率
        stem(BPFI, 0.05, 'b', 'LineWidth', 2);
        text(BPFI, 0.055, 'BPFI', 'Color', 'b', 'FontSize', 8); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        % 标记滚动体故障特征频率
        stem(BSF, 0.05, 'm', 'LineWidth', 2);
        text(BSF, 0.055, 'BSF', 'Color', 'm', 'FontSize', 8); % 代码作者:北辰single，B站同名
        
        % 标记保持架故障特征频率
        stem(FTF, 0.05, 'c', 'LineWidth', 2);
        text(FTF, 0.055, 'FTF', 'Color', 'c', 'FontSize', 8);
         % 代码作者:北辰single，B站同名
        % 缩放x轴以更好地显示特征频率 % 代码作者:北辰single，B站同名
        xlim([0, max([fr, BPFO, BPFI, BSF, FTF]) * 5]);
        
        saveas(gcf, fullfile(figDir, sprintf('问题1_FFT频谱_%s_%s.png', dataNumber, faultType)));
        print(fullfile(figDir, sprintf('问题1_FFT频谱_%s_%s.png', dataNumber, faultType)), '-dpng', '-r300');
        close; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
         % 代码作者:北辰single，B站同名
        % 小波分解
        [c, l] = wavedec(segment, decompositionLevel, waveletName);
        
        % 重构各层信号
        a4 = wrcoef('a', c, l, waveletName, decompositionLevel);
        d1 = wrcoef('d', c, l, waveletName, 1);
        d2 = wrcoef('d', c, l, waveletName, 2); % 代码作者:北辰single，B站同名
        d3 = wrcoef('d', c, l, waveletName, 3);
        d4 = wrcoef('d', c, l, waveletName, 4); % 北辰single独家开发，转载请注明出处
        
        % 绘制小波分解结果
        figure('visible', 'off');
        
        subplot(6, 1, 1); % 北辰single独家开发，转载请注明出处
        plot(segment);
        title(sprintf('%s-%s 原始信号分段', dataNumber, faultType), 'FontSize', 12); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        subplot(6, 1, 2);
        plot(a4);
        title('近似系数 a4', 'FontSize', 10);
        
        subplot(6, 1, 3);
        plot(d4);
        title('细节系数 d4', 'FontSize', 10); % 代码作者:北辰single，B站同名 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        subplot(6, 1, 4);
        plot(d3);
        title('细节系数 d3', 'FontSize', 10);
        
        subplot(6, 1, 5);
        plot(d2); % 版权所有:B站北辰single，请勿抄袭盗用
        title('细节系数 d2', 'FontSize', 10); % 版权所有:B站北辰single，请勿抄袭盗用
        
        subplot(6, 1, 6);
        plot(d1);
        title('细节系数 d1', 'FontSize', 10);
        
        saveas(gcf, fullfile(figDir, sprintf('问题1_小波分解_%s_%s.png', dataNumber, faultType)));
        print(fullfile(figDir, sprintf('问题1_小波分解_%s_%s.png', dataNumber, faultType)), '-dpng', '-r300');
        close; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    end
end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 关闭进度条
close(h);

%% 创建标签文本，便于可视化
labelNames = cell(size(labels)); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 代码作者:北辰single，B站同名
for i = 1:length(labels)
    switch labels(i)
        case 0
            labelNames{i} = 'N';
        case 1
            labelNames{i} = 'IR';
        case 2
            labelNames{i} = 'OR'; % 版权所有:B站北辰single，请勿抄袭盗用
        case 3 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            labelNames{i} = 'B';
        otherwise
            labelNames{i} = 'Unknown';
    end
end
 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 转换为分类变量
labelsCategorical = categorical(labelNames);

%% 特征规范化
normalizedFeatures = normalize(features);

%% 特征选择 % 代码作者:北辰single，B站同名 % 代码作者:北辰single，B站同名
% 使用ReliefF算法选择重要特征
k = 10; % k最近邻
numFeaturesToSelect = min(50, size(normalizedFeatures, 2)); % 最多选择50个特征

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

% 创建特征表格
featureTable = array2table(features);
% 添加标签列
featureTable.Label = labels;
featureTable.LabelName = labelNames;
featureTable.FileName = fileNames'; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 提取传感器位置和故障类型信息 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
sensorPositions = cellfun(@(x) x.SensorPosition, signalInfo, 'UniformOutput', false);
faultTypes = cellfun(@(x) x.FaultType, signalInfo, 'UniformOutput', false);
rpms = cellfun(@(x) x.RPM, signalInfo);
featureTable.SensorPosition = sensorPositions';
featureTable.FaultType = faultTypes';
featureTable.RPM = rpms';

% 保存特征表格 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
writetable(featureTable, fullfile(resultDir, '问题1_特征表格.xlsx')); % 北辰single独家开发，转载请注明出处

% 创建和保存特征权重表格
featureWeightsTable = table(ranks', weights(ranks)', 'VariableNames', {'FeatureIndex', 'Weight'});
writetable(featureWeightsTable, fullfile(resultDir, '问题1_特征权重.xlsx'));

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