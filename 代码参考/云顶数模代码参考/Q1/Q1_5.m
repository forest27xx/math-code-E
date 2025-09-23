clc; clear; close all;

% 加载清洗后的数据集
load('DE_data_12kHz_clean.mat', 'DE_data_12kHz_clean');
load('FE_data_12kHz_clean.mat', 'FE_data_12kHz_clean');
load('DE_data_48kHz_clean.mat', 'DE_data_48kHz_clean');
load('Normal_data_48kHz_clean.mat', 'Normal_data_48kHz_clean');

% 处理48kHz驱动端数据
DE_data_48kHz_resampled = DE_data_48kHz_clean;
for i = 1:height(DE_data_48kHz_resampled)
    % 降采样振动信号
    original_signal = DE_data_48kHz_resampled.acc_time{i};
    DE_data_48kHz_resampled.acc_time{i} = downsample_48k_to_12k(original_signal);
    
    % 更新采样频率
    DE_data_48kHz_resampled.fs(i) = 12000;
end

% 处理48kHz正常数据中的DE信号
normal_de_data = Normal_data_48kHz_clean(:, {'WorkStatus', 'FaultSize', 'LoadHorsepower', 'RPM', 'FileName'});
normal_de_data.DE_time = Normal_data_48kHz_clean.DE_time;
normal_de_data.FE_time = Normal_data_48kHz_clean.FE_time;
normal_de_data.fs = repmat(48000, height(normal_de_data), 1);  % 原始采样频率
normal_de_data.MeasurementDirection = repmat({'N/A'}, height(normal_de_data), 1);  % 正常状态无测量方向

for i = 1:height(normal_de_data)
    % 降采样振动信号
    original_signal = normal_de_data.DE_time{i};
    normal_de_data.DE_time{i} = downsample_48k_to_12k(original_signal);
    original_signal = normal_de_data.FE_time{i};
    normal_de_data.FE_time{i} = downsample_48k_to_12k(original_signal);
    % 更新采样频率
    normal_de_data.fs(i) = 12000;
end

% 统一列名和格式
DE_data_12kHz_clean.Properties.VariableNames{'acc_time'} = 'acc_time';
DE_data_48kHz_resampled.Properties.VariableNames{'acc_time'} = 'acc_time';

% 合并所有驱动端数据
combined_DE_data = [DE_data_12kHz_clean; DE_data_48kHz_resampled(:,1:7)];

% % 保存合并后的数据
save('DE_12kHz_clean.mat', 'combined_DE_data', '-v7.3');
save('normal_12kHz_clean.mat', 'normal_de_data', '-v7.3');
save('FE_12kHz_clean.mat', 'FE_data_12kHz_clean', '-v7.3');

% 可视化验证
fig1 = figure('Position', [100, 100, 1200, 500]);
% 原始48kHz信号 (前0.02秒)
subplot(1, 2, 1);
original_signal = DE_data_48kHz_clean.acc_time{1};
time_original = (0:length(original_signal)-1)/48000;
plot(time_original(1:960), original_signal(1:960), 'b');
title('原始48kHzDE信号 (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;

% 降采样后12kHz信号
subplot(1, 2, 2);
downsampled_signal = DE_data_48kHz_resampled.acc_time{1};
time_downsampled = (0:length(downsampled_signal)-1)/12000;
plot(time_downsampled(1:240), downsampled_signal(1:240), 'r');
title('降采样12kHzDE信号 (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;
sgtitle('48kHzDE信号降采样效果验证', 'FontSize', 14);


% 可视化验证
fig2 = figure('Position', [100, 100, 1200, 500]);
% 原始48kHz正常信号 (前0.02秒)
subplot(2, 2, 1);
original_signal = Normal_data_48kHz_clean.DE_time{1};
time_original = (0:length(original_signal)-1)/48000;
plot(time_original(1:960), original_signal(1:960), 'b');
title('原始48kHz正常信号DE (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;

% 降采样后12kHz信号
subplot(2, 2, 2);
downsampled_signal = normal_de_data.DE_time{1};
time_downsampled = (0:length(downsampled_signal)-1)/12000;
plot(time_downsampled(1:240), downsampled_signal(1:240), 'r');
title('降采样12kHz正常信号DE (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;
sgtitle('48kHz正常信号降采样效果验证', 'FontSize', 14);

% 可视化验证
% fig3 = figure('Position', [100, 100, 1200, 500]);
% 原始48kHz正常信号 (前0.02秒)
subplot(2, 2, 3);
original_signal = Normal_data_48kHz_clean.FE_time{1};
time_original = (0:length(original_signal)-1)/48000;
plot(time_original(1:960), original_signal(1:960), 'b');
title('原始48kHz正常信号FE (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;

% 降采样后12kHz信号
subplot(2, 2, 4);
downsampled_signal = normal_de_data.FE_time{1};
time_downsampled = (0:length(downsampled_signal)-1)/12000;
plot(time_downsampled(1:240), downsampled_signal(1:240), 'r');
title('降采样12kHz正常信号FE (前0.02秒)');
xlabel('时间 (秒)');
ylabel('加速度 (g)');
grid on;
sgtitle('48kHz正常信号降采样效果验证', 'FontSize', 14);

saveas(fig1, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'DE故障降采样对比.svg'));
saveas(fig1, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'DE故障降采样对比.fig'));
saveas(fig2, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', '无故障降采样对比.svg'));
saveas(fig2, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', '无故障降采样对比.fig'));

%% 子函数
% 降采样函数：48kHz → 12kHz (降采样因子=4)
function downsampled_signal = downsample_48k_to_12k(signal)
    % 设计抗混叠滤波器 (截止频率=6kHz, 通带波纹0.1dB, 阻带衰减80dB)
    fs_original = 48000;
    fs_target = 12000;
    decimation_factor = fs_original / fs_target;
    
    % 使用FIR滤波器设计
    filter_order = 100;  % 滤波器阶数
    cutoff_freq = 6000 / (fs_original/2);  % 归一化截止频率
    fir_filter = designfilt('lowpassfir', ...
                            'FilterOrder', filter_order, ...
                            'CutoffFrequency', cutoff_freq, ...
                            'DesignMethod', 'window', ...
                            'Window', 'hamming');
    
    % 滤波处理
    filtered_signal = filtfilt(fir_filter, signal);
    
    % 降采样
    downsampled_signal = downsample(filtered_signal, decimation_factor);
end