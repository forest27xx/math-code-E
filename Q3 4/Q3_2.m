clc; clear; close all;

% 加载清洗后的数据集
load('32kHz_target_data.mat', 'formattedData');
DE_data_32kHz_clean = formattedData;

fs_original = 32000;
fs_target   = 12000;
p = 3;    % 上采样因子
q = 8;    % 下采样因子（32k * 3 / 8 = 12k）

% -------- 信号列识别 --------
vars = DE_data_32kHz_clean.Properties.VariableNames;
candCols = {'acc_time','DE_time'};
sigCol = candCols{find(ismember(candCols, vars), 1, 'first')};
assert(~isempty(sigCol), '未找到信号列 acc_time 或 DE_time，请检查 DE_data_32kHz_clean。');

% -------- 拷贝并降采样 --------
DE_data_32kHz_resampled = DE_data_32kHz_clean;  % 深拷贝
nRow = height(DE_data_32kHz_resampled);

% 确保信号列为 cell（每格一段向量）
if ~iscell(DE_data_32kHz_resampled.(sigCol))
    error('列 %s 必须为 cell，每个单元包含一个向量信号。', sigCol);
end

for i = 1:nRow
    x = DE_data_32kHz_clean.(sigCol){i};
    if isempty(x), DE_data_32kHz_resampled.(sigCol){i} = x; continue; end
    x = x(:);  % 列向量
    y = resample_32k_to_12k(x, p, q);        % 抗混叠 + 有理因子重采样
    DE_data_32kHz_resampled.(sigCol){i} = y;
end

% -------- 更新/创建 fs 列 --------
if ismember('fs', vars)
    DE_data_32kHz_resampled.fs(:) = fs_target;
else
    DE_data_32kHz_resampled.fs = repmat(fs_target, nRow, 1);
end

% -------- 保存结果 --------
target_data_12kHz = DE_data_32kHz_resampled;
save('target_data_12kHz.mat', 'target_data_12kHz', '-v7.3');


%% ================== 可视化验证（前1秒） ==================
if nRow >= 1 && ~isempty(DE_data_32kHz_clean.(sigCol){1})
    fig = figure('Color','w','Position',[100 100 1200 480]);
    tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

    % 原始 32 kHz 信号前1s
    nexttile;
    x0 = DE_data_32kHz_clean.(sigCol){1}(:);
    t0 = (0:length(x0)-1)/fs_original;
    nShow0 = min(numel(x0), round(1*fs_original));
    plot(t0(1:nShow0), x0(1:nShow0), 'b-', 'LineWidth', 1.0);
    grid on; xlabel('时间 (s)'); ylabel('加速度'); 
    title('原始 32 kHz 信号（前 1 s）');

    % 重采样 12 kHz 信号前1s
    nexttile;
    y0 = DE_data_32kHz_resampled.(sigCol){1}(:);
    t1 = (0:length(y0)-1)/fs_target;
    nShow1 = min(numel(y0), round(1*fs_target));
    plot(t1(1:nShow1), y0(1:nShow1), 'r-', 'LineWidth', 1.0);
    grid on; xlabel('时间 (s)'); ylabel('加速度'); 
    title('重采样 12 kHz 信号（前 1 s）');

end

%% ================== 子函数 ==================
function y = resample_32k_to_12k(x, p, q)
% 有理因子重采样（32k→12k, p=3, q=8），内置 Kaiser 抗混叠滤波
% x: 列向量
% y: 列向量
    arguments
        x (:,1) double
        p (1,1) {mustBeInteger,mustBePositive} = 3
        q (1,1) {mustBeInteger,mustBePositive} = 8
    end
    % MATLAB 的 resample 内置抗混叠滤波（Kaiser 窗），等效 upfirdn 流水线
    y = resample(x, p, q);  % 输出为列向量
end