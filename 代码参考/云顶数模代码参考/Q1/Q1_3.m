clc; clear; close all;

% 数据集配置
datasets = {
    struct('name', '12kHz_DE_data', 'file', '12kHz_DE_data.mat', 'sensors', {{'DE_time'}}, 'fs', 12000),...
    struct('name', '12kHz_FE_data', 'file', '12kHz_FE_data.mat', 'sensors', {{'FE_time'}}, 'fs', 12000),...
    struct('name', '48kHz_DE_data', 'file', '48kHz_DE_data.mat', 'sensors', {{'DE_time'}}, 'fs', 48000),...
    struct('name', '48kHz_Normal_data', 'file', '48kHz_Normal_data.mat', 'sensors', {{'DE_time','FE_time'}}, 'fs', 48000)
};

% 创建保存可视化结果的目录
if ~exist('visualization_results', 'dir')
    mkdir('visualization_results');
end

% 颜色配置
colors = lines(7);
faultColors = containers.Map;
faultColors('OR') = [0.85, 0.33, 0.10]; % 外圈故障 - 橙色
faultColors('IR') = [0.00, 0.45, 0.74]; % 内圈故障 - 蓝色
faultColors('B')  = [0.49, 0.18, 0.56]; % 滚动体故障 - 紫色
faultColors('N')  = [0.47, 0.67, 0.19]; % 正常状态 - 绿色

% 遍历所有数据集
for d_idx = 1:length(datasets)
    dataset = datasets{d_idx};
    fprintf('处理数据集: %s\n', dataset.name);
    
    % 加载数据
    data = load(dataset.file);
    formattedData = data.formattedData;
    
    % 创建图窗
    fig = figure('Name', dataset.name, 'Position', [100, 100, 1200, 800], 'Color', 'w');
    
    % 按工作状态分组
    [groups, groupIDs] = findgroups(formattedData.WorkStatus);
    uniqueGroups = unique(groupIDs);
    
    % 为每个状态组创建子图
    for g_idx = 1:length(uniqueGroups)
        group = uniqueGroups{g_idx};
        groupData = formattedData(strcmp(formattedData.WorkStatus, group), :);
        
        % 随机选择2个样本（正常状态全选）
        if strcmp(group, 'N') || height(groupData) <= 2
            sampleIndices = 1:height(groupData);
        else
            sampleIndices = randperm(height(groupData), 2);
        end
        
        % 创建子图
        for s_idx = 1:length(sampleIndices)
            idx = sampleIndices(s_idx);
            sampleData = groupData(idx, :);
            
            % 计算子图位置
            subplotIdx = (g_idx-1)*length(sampleIndices) + s_idx;
            subplot(length(uniqueGroups), max(2, length(sampleIndices)), subplotIdx);
            
            % 绘制所有传感器数据
            hold on;
            for sen_idx = 1:length(dataset.sensors)
                sensor = dataset.sensors{sen_idx};
                
                % 提取时间序列数据
                ts_data = sampleData.(sensor){1};
                
                % 取前0.1秒的数据 (避免图太密集)
                numPoints = min(length(ts_data), round(0.1 * dataset.fs));
                ts_data = ts_data(1:numPoints);
                
                % 创建时间轴
                time = (0:numPoints-1)/dataset.fs;
                
                % 绘制时间序列
                plot(time, ts_data, 'LineWidth', 1.5, ...
                    'Color', colors(sen_idx, :), ...
                    'DisplayName', strrep(sensor, ' ', ' '));
            end
            
            % 添加标题和信息
%             titleStr = sprintf('%s状态', group);
%             if ~strcmp(group, 'N')
%                 titleStr = [titleStr, sprintf(' (故障尺寸: %s英寸)', sampleData.FaultSize{1})];
%             end
%             title(titleStr, 'FontSize', 12, 'FontWeight', 'bold');
            
            % 添加附加信息
            FileNameTemp = replace(sampleData.FileName{1},"_","-");
            infoStr = {sprintf('载荷: %d马力', sampleData.LoadHorsepower), ...
                      sprintf('转速: %d RPM', sampleData.RPM), ...
                      sprintf('文件: %s', FileNameTemp)};
            text(0.05, 0.95, infoStr, 'Units', 'normalized', ...
                 'FontSize', 9, 'BackgroundColor', [1, 1, 1, 0.7]);
            
            % 设置坐标轴
            xlabel('时间 (秒)', 'FontSize', 10);
            ylabel('加速度 (g)', 'FontSize', 10);
            grid on;
            box on;
            
            % 添加图例
            if length(dataset.sensors) > 1
                legend('show', 'Location', 'best');
            end
            
            % 设置美观的颜色
            ax = gca;
            ax.Color = [0.95, 0.95, 0.95];
            ax.XColor = [0.3, 0.3, 0.3];
            ax.YColor = [0.3, 0.3, 0.3];
            ax.LineWidth = 1.2;
        end
    end
    
    % 添加整体标题
    titleTemp = replace(dataset.name,"_","-");
    sgtitle(sprintf('轴承状态可视化 - %s (采样率: %d Hz)', titleTemp, dataset.fs), ...
            'FontSize', 14, 'FontWeight', 'bold');
    
    % 调整布局
    set(fig, 'Units', 'Inches');
    pos = get(fig, 'Position');
    set(fig, 'PaperPositionMode', 'Auto', 'PaperUnits', 'Inches', 'PaperSize', [pos(3), pos(4)]);
    
    % 保存图像
    saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', [dataset.name, '_time_domain.svg']));
    fprintf('已保存可视化结果: %s\n\n', [dataset.name, '_time_domain.svg']);
    saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', [dataset.name, '_time_domain.fig']));
    fprintf('已保存可视化结果: %s\n\n', [dataset.name, '_time_domain.fig']);
end

% 创建特征统计可视化
create_feature_statistics(datasets);

%% 特征统计可视化函数
function create_feature_statistics(datasets)
    % 创建特征统计图窗
    fig = figure('Name', 'FeatureStatistics', 'Position', [100, 100, 1400, 800], 'Color', 'w');
    
    % 为每个数据集创建子图
    for d_idx = 1:length(datasets)
        dataset = datasets{d_idx};
        data = load(dataset.file);
        formattedData = data.formattedData;
        
        % 计算统计特征
        stats = table();
        for i = 1:height(formattedData)
            for sen_idx = 1:length(dataset.sensors)
                sensor = dataset.sensors{sen_idx};
                ts_data = formattedData.(sensor){i};
                
                % 计算时域特征
                stats.WorkStatus{i} = formattedData.WorkStatus{i};
                stats.RMS(i) = rms(ts_data);
                stats.Kurtosis(i) = kurtosis(ts_data);
                stats.Peak2Peak(i) = peak2peak(ts_data);
            end
        end
        
        % 创建子图
        subplot(2, 2, d_idx);
        
        % 按工作状态分组
        groups = unique(stats.WorkStatus);
        groupData = cell(1, length(groups));
        for g = 1:length(groups)
            groupData{g} = stats.RMS(strcmp(stats.WorkStatus, groups{g}));
        end
        
        % 绘制箱线图
        boxplot(stats.RMS, stats.WorkStatus, 'Colors', [0.8, 0.2, 0.2; 0.2, 0.6, 0.8; 0.6, 0.3, 0.7; 0.3, 0.7, 0.3], ...
               'Labels', groups, 'GroupOrder', groups);
        
        % 美化图形
        titleTemp = replace(dataset.name,"_","-");
        title(sprintf('%s数据集 - 时域特征统计', titleTemp), 'FontSize', 12, 'FontWeight', 'bold');
        ylabel('RMS值', 'FontSize', 10);
        grid on;
        box on;
        set(gca, 'FontSize', 9);
    end
    
    % 添加整体标题
    sgtitle('轴承振动信号时域特征统计比较', 'FontSize', 14, 'FontWeight', 'bold');
    
    % 保存图像
    saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'feature_statistics.svg'));
    saveas(fig, fullfile('E:\Forest\Desktop\数学建模E题\代码参考\云顶数模代码参考\Q1\fig_out', 'feature_statistics.fig'));
    fprintf('已保存特征统计结果: feature_statistics.png\n');
end