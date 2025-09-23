clc; clear; close all;

% 加载清洗后的数据集
DE = load('DE_12kHz_clean.mat','combined_DE_data').combined_DE_data;
FE = load('FE_12kHz_clean.mat','FE_data_12kHz_clean').FE_data_12kHz_clean;
normal = load('normal_12kHz_clean.mat', 'normal_de_data').normal_de_data;
% 设置参数
n_cycles = 10; % 每个样本包含10个旋转周期
% 处理驱动端数据
proedDE = process_dataset(DE, 'acc_time',  n_cycles);
% 处理风扇端数据
proedFE = process_dataset(FE, 'acc_time',  n_cycles);
% 处理正常数据
proedNormal = process_normal_dataset(normal,  n_cycles);
save('proedDE.mat', 'proedDE', '-v7.3');
save('proedFE.mat', 'proedFE', '-v7.3');
save('proedNormal.mat', 'proedNormal', '-v7.3');


function segmented_data = process_dataset(tbl, signal_col,  n_cycles)
% 加载数据
% data = load(filename);
% var_name = fieldnames(data);
% tbl = data.(var_name{1});

% 初始化结果表
segmented_data = table();

% 遍历每个样本
for i = 1:height(tbl)
    % 获取当前样本数据
    signal = tbl.(signal_col){i};
    rpm = tbl.RPM(i);
    fs = 12000;  % 采样频率

    % 计算旋转频率和周期
    f_rotational = rpm / 60;  % 旋转频率 (Hz)
    T_period = 1 / f_rotational;  % 旋转周期 (秒)

    % 计算每个周期的采样点数
    samples_per_cycle = round(fs * T_period);

    % 计算分段长度
    segment_length = n_cycles * samples_per_cycle;

    % 计算可分段的数目
    num_segments = floor(length(signal) / segment_length);

    % 分段处理
    for seg = 1:num_segments
        % 获取当前区段
        start_idx = (seg - 1) * segment_length + 1;
        end_idx = seg * segment_length;
        segment_signal = signal(start_idx:end_idx);

        % 创建新行数据
        new_row = tbl(i, :);
        new_row.(signal_col) = {segment_signal};
        new_row.SegmentIndex = seg;
        new_row.SamplesPerCycle = samples_per_cycle;
        new_row.SegmentLength = segment_length;
        new_row.StartIndex = start_idx;
        new_row.EndIndex = end_idx;

        % 添加到结果表
        segmented_data = [segmented_data; new_row];
    end
end
end

function segmented_data = process_normal_dataset(normal_data, n_cycles)
    % 初始化结果表
    segmented_data = table();
    
    % 遍历每个正常样本
    for i = 1:height(normal_data)
        % 获取当前样本的RPM和采样频率
        rpm = normal_data.RPM(i);
        fs = normal_data.fs(i);
        
        % 计算旋转频率和周期
        f_rotational = rpm / 60;  % 旋转频率 (Hz)
        T_period = 1 / f_rotational;  % 旋转周期 (秒)
        
        % 计算每个周期的采样点数
        samples_per_cycle = round(fs * T_period);
        
        % 计算分段长度
        segment_length = n_cycles * samples_per_cycle;
        
        % 获取DE和FE信号
        de_signal = normal_data.DE_time{i};
        fe_signal = normal_data.FE_time{i};
        
        % 确保两个信号长度相同
        min_length = min(length(de_signal), length(fe_signal));
        de_signal = de_signal(1:min_length);
        fe_signal = fe_signal(1:min_length);
        
        % 计算可分段的数目
        num_segments = floor(min_length / segment_length);
        
        % 分段处理
        for seg = 1:num_segments
            % 获取当前区段
            start_idx = (seg - 1) * segment_length + 1;
            end_idx = seg * segment_length;
            
            % 创建新行数据
            new_row = normal_data(i, :);
            
            % 设置DE和FE信号分段
            new_row.DE_time = {de_signal(start_idx:end_idx)};
            new_row.FE_time = {fe_signal(start_idx:end_idx)};
            
            % 添加分段元数据
            new_row.SegmentIndex = seg;
            new_row.SamplesPerCycle = samples_per_cycle;
            new_row.SegmentLength = segment_length;
            new_row.StartIndex = start_idx;
            new_row.EndIndex = end_idx;
            
            % 添加到结果表
            segmented_data = [segmented_data; new_row];
        end
    end
end