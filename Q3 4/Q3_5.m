clc; clear; close all; rng(0);

%% =========== 全局字体与显示设置（中文展示） ===========
set(0,'DefaultAxesFontName','SimSun');    % 坐标轴字体改为宋体
set(0,'DefaultTextFontName','SimSun');    % 图中文字字体改为宋体

%% ------------ 超参数 ------------
confidenceThreshold = 0.9;    % 伪标签置信度门限（0-1）
useCORAL = true;              % 是否使用 CORAL 对齐
retrainWithPseudo = true;     % 是否用高置信伪样本微调/重训练
numPC = 30;                   % t-SNE/PCA 可视化时先降维到 numPC（若特征很多）
numPermute = 30;              % 置换重要性重复次数
plotFolder = 'figures_transfer';
if ~exist(plotFolder,'dir'), mkdir(plotFolder); end

%% ------------ 加载数据并打乱源域行（随机化） ------------
fprintf('正在加载特征文件...\n');
s = load('SourceDomain_Feature.mat');
t = load('target_data_Feature.mat');

% 读取表变量
srcTable = find_table_in_struct(s, 'SourceDomain_Feature');
tgtTable = find_table_in_struct(t, 'target_data_Feature');

% 在训练前对源域行进行随机打乱（shuffle）
srcTable = srcTable(randperm(height(srcTable)), :);

% 确保 WorkStatus 存在于源数据中
if ~ismember('WorkStatus', srcTable.Properties.VariableNames)
    error('SourceDomain_Feature 必须包含列 WorkStatus（标签）。');
end

fprintf('源域样本数: %d, 目标域样本数: %d\n', height(srcTable), height(tgtTable));

%% ------------ 特征对齐：取共同特征（变量名交集），并去除非数值列 ------------
% 取变量名交集（排除标签列）
srcNames = srcTable.Properties.VariableNames;
tgtNames = tgtTable.Properties.VariableNames;
commonNames = intersect(srcNames, tgtNames);

% 排除 WorkStatus 等非特征列
commonNames = setdiff(commonNames, {'WorkStatus'});

% 建立特征矩阵
Xs = table2array(srcTable(:, commonNames));
Xt = table2array(tgtTable(:, commonNames));

% 记录原始特征名顺序
FeatureNames = commonNames;

% 数值处理：如果有 NaN 则用中位数填补（按列）
Xall = [Xs; Xt];
for j = 1:size(Xall,2)
    col = Xall(:,j);
    if any(isnan(col))
        col(isnan(col)) = nanmedian(col);
    end
    Xall(:,j) = col;
end
Xs = Xall(1:size(Xs,1),:);
Xt = Xall(size(Xs,1)+1:end,:);

% 标准化（zscore）基于源域统计量（防止目标数据泄露信息）
mu = mean(Xs,1);
sigma = std(Xs,0,1); sigma(sigma==0) = 1;
Xs_z = (Xs - mu) ./ sigma;
Xt_z = (Xt - mu) ./ sigma;

%% ------------ 检测并展示跨域分布差异（事前可解释/迁移过程可解释基础） ------------
fprintf('计算各特征的 KS 检验 p 值（源 vs 目标）...\n');
pvals = zeros(1,size(Xs_z,2));
for j = 1:size(Xs_z,2)
    try
        [~,p] = kstest2(Xs_z(:,j), Xt_z(:,j));
    catch
        p = NaN;
    end
    pvals(j) = p;
end

alpha = 0.01;
driftIdx = find(pvals < alpha);
[~,driftOrder] = sort(pvals);
topDrift = FeatureNames(driftOrder(1:min(10,numel(driftOrder))));

fprintf('按 KS p 值排序的最显著漂移特征（前 10）：\n'); disp(topDrift');

% 可视化：绘制若干最显著漂移特征的密度对比（中文标题）
numShow = min(6, numel(driftIdx));
figure('Units','normalized','Position',[0.05 0.05 0.9 0.7]);
for k = 1:numShow
    idx = driftOrder(k);
    subplot(2,ceil(numShow/2),k);
    hold on;
    histogram(Xs_z(:,idx),50,'Normalization','pdf','FaceAlpha',0.4);
    histogram(Xt_z(:,idx),50,'Normalization','pdf','FaceAlpha',0.4);
    title(sprintf('%s (p=%.2e)', FeatureNames{idx}, pvals(idx)), 'FontName','SimSun');
    xlabel('zscore', 'FontName','SimSun'); ylabel('概率密度', 'FontName','SimSun');
    legend({'源域','目标域'}, 'FontName','SimSun');
    box on; grid on;
end
saveas(gcf, fullfile(plotFolder,'feature_drift_top.png'));

%% ------------ 特征对齐：CORAL ------------
Xs_aligned = Xs_z;
Xt_aligned = Xt_z;
if useCORAL
    fprintf('正在应用 CORAL 对齐（源域协方差 -> 目标域）...\n');
    Xs_aligned = coral_transform(Xs_z, Xt_z);
    % 对齐后再 zscore（基于合并均值方差）
    Xall_al = [Xs_aligned; Xt_z];
    Xall_mu = mean(Xall_al,1);
    Xall_sigma = std(Xall_al,0,1); Xall_sigma(Xall_sigma==0)=1;
    Xs_aligned = (Xs_aligned - Xall_mu) ./ Xall_sigma;
    Xt_aligned = (Xt_z - Xall_mu) ./ Xall_sigma;
else
    Xs_aligned = Xs_z;
    Xt_aligned = Xt_z;
end

% 可视化：PCA 展示迁移前后（中文标题）
fprintf('进行 PCA 可视化（迁移前后）...\n');
[coeff, ~, ~, ~, ~] = pca([Xs_z; Xt_z]);
Zpre = ([Xs_z; Xt_z] - mean([Xs_z; Xt_z])) * coeff(:,1:2);
Zpost = ([Xs_aligned; Xt_aligned] - mean([Xs_aligned; Xt_aligned])) * coeff(:,1:2);

ns = size(Xs_z,1);
figure('Units','normalized','Position',[0.05 0.05 0.9 0.5]);
subplot(1,2,1);
gscatter(Zpre(1:ns,1), Zpre(1:ns,2), srcTable.WorkStatus, lines, 'o', 8); hold on;
scatter(Zpre(ns+1:end,1), Zpre(ns+1:end,2), 36, 'k', 'x');
title('PCA 可视化（对齐前）', 'FontName','SimSun');
legend('show','Location','best'); grid on; axis equal;
subplot(1,2,2);
gscatter(Zpost(1:ns,1), Zpost(1:ns,2), srcTable.WorkStatus, lines, 'o', 8); hold on;
scatter(Zpost(ns+1:end,1), Zpost(ns+1:end,2), 36, 'k', 'x');
title('PCA 可视化（对齐后）', 'FontName','SimSun');
legend('show','Location','best'); grid on; axis equal;
saveas(gcf, fullfile(plotFolder,'pca_pre_post_coral.png'));

%% ------------ 训练源域基线分类器（Bagged Trees） ------------
fprintf('训练源域基线分类器（Bagged Trees）...\n');
Ysrc = srcTable.WorkStatus; % categorical or cellstr
if ~iscategorical(Ysrc)
    Ysrc = categorical(Ysrc);
end

t = templateTree('MaxNumSplits', 50);
Mdl_base = fitcensemble(Xs_aligned, Ysrc, 'Method','Bag', 'Learners', t, 'NumLearningCycles',100);
cv = crossval(Mdl_base,'KFold',5);
oosLoss = kfoldLoss(cv);
fprintf('源域基线交叉验证 Loss: %.4f，估计准确率: %.2f%%\n', oosLoss, (1-oosLoss)*100);

baseModel = Mdl_base;

%% ------------ 在目标域上做预测，得到伪标签（带置信度） ------------
[labels_pred, scores] = predict(baseModel, Xt_aligned);
[scoreMax, idxMax] = max(scores, [], 2);

highConfIdx = find(scoreMax >= confidenceThreshold);
fprintf('找到高置信伪样本: %d / %d （阈值 %.2f）\n', numel(highConfIdx), size(Xt_aligned,1), confidenceThreshold);

% 可视化：目标预测置信度与预测分布（中文）
figure('Units','normalized','Position',[0.1 0.1 0.6 0.45]);
subplot(1,2,1);
histogram(scoreMax,20);
xlabel('最大预测概率', 'FontName','SimSun'); ylabel('样本数', 'FontName','SimSun');
title('目标域预测置信度分布', 'FontName','SimSun');

subplot(1,2,2);
if isempty(labels_pred)
    bar(0);
else
    cats = categories(categorical(labels_pred));
    counts = countcats(categorical(labels_pred));
    bar(categorical(cats), counts);
    title('目标域预测类别分布', 'FontName','SimSun');
    ylabel('样本数', 'FontName','SimSun');
end
saveas(gcf, fullfile(plotFolder,'target_pred_conf_dist.png'));

%% ------------ 用高置信伪样本与源域样本一起微调/重训练 ------------
if retrainWithPseudo && ~isempty(highConfIdx)
    Xt_pseudo = Xt_aligned(highConfIdx, :);
    Yt_pseudo = labels_pred(highConfIdx);
    X_comb = [Xs_aligned; Xt_pseudo];
    Y_comb = [cellstr(Ysrc); cellstr(Yt_pseudo)];
    Y_comb = categorical(Y_comb);
    w = ones(size(X_comb,1),1);
    w(end-numel(highConfIdx)+1:end) = 1.8; % 给伪标签更高权重

    fprintf('使用 %d 个高置信伪样本微调训练模型...\n', numel(highConfIdx));
    Mdl_adapt = fitcensemble(X_comb, Y_comb, 'Method','Bag', 'Learners', t, 'NumLearningCycles',120, 'Weights', w);
else
    Mdl_adapt = baseModel;
end

%% ------------ 对目标域做最终预测并保存标签 ------------
[finalLabels, finalScores] = predict(Mdl_adapt, Xt_aligned);
PredLabels = cellstr(finalLabels);
PredScores = finalScores; % 每行类概率
targetFeatureTable = tgtTable(:, FeatureNames); % keep order

save('target_predicted_labels.mat', 'PredLabels', 'PredScores', 'targetFeatureTable');

fprintf('已保存 target_predicted_labels.mat （包含 PredLabels, PredScores, targetFeatureTable）。\n');

%% ------------ 可解释性分析（事后）：置换重要性 & 类中心对比 ------------
fprintf('计算源域验证集上的置换重要性（permutation importance）...\n');
cvpt = cvpartition(Ysrc,'HoldOut',0.2);
X_tr = Xs_aligned(training(cvpt),:);
Y_tr = Ysrc(training(cvpt));
X_val = Xs_aligned(test(cvpt),:);
Y_val = Ysrc(test(cvpt));

M_temp = fitcensemble(X_tr, Y_tr, 'Method','Bag','Learners',t,'NumLearningCycles',100);

baseAcc = 1 - loss(M_temp, X_val, Y_val, 'LossFun','classiferror');
permImp = zeros(numPermute, size(X_val,2));
for k = 1:numPermute
    for j = 1:size(X_val,2)
        Xv = X_val;
        Xv(:,j) = Xv(randperm(size(Xv,1)), j); % 打乱第 j 列
        acc = 1 - loss(M_temp, Xv, Y_val, 'LossFun','classiferror');
        permImp(k,j) = baseAcc - acc; % 准确率下降量
    end
end
permMean = mean(permImp,1);
[~,impOrder] = sort(permMean,'descend');

% 可视化 top features importance
topk = min(12, numel(FeatureNames));
figure('Units','normalized','Position',[0.05 0.05 0.6 0.6]);
barh(permMean(impOrder(1:topk)));
yticks(1:topk); yticklabels(FeatureNames(impOrder(1:topk)));
xlabel('置换重要性（准确率下降量）', 'FontName','SimSun');
title('置换重要性 - 关键特征（源域验证）', 'FontName','SimSun');
grid on; saveas(gcf, fullfile(plotFolder,'perm_importance_source.png'));

% 类中心分析：源域各类均值 & 目标域预测类均值
fprintf('计算类中心（源域 vs 目标域预测）...\n');
srcCats = categories(Ysrc);
centroid_src = zeros(numel(srcCats), size(Xs_aligned,2));
for i = 1:numel(srcCats)
    idx = Ysrc == srcCats{i};
    centroid_src(i,:) = mean(Xs_aligned(idx,:),1);
end

predCats = categories(categorical(finalLabels));
centroid_tgt = zeros(numel(predCats), size(Xt_aligned,2));
for i = 1:numel(predCats)
    idx = strcmp(finalLabels, predCats{i});
    if any(idx)
        centroid_tgt(i,:) = mean(Xt_aligned(idx,:),1);
    else
        centroid_tgt(i,:) = nan(1,size(Xt_aligned,2));
    end
end

% 选 top important features 展示类均值差异热图
topIdx = impOrder(1: min(12, length(impOrder)));
figure('Units','normalized','Position',[0.05 0.05 0.75 0.6]);
imagesc([centroid_src(:,topIdx); centroid_tgt(:,topIdx)]);
colorbar; colormap('parula');
yt = [strcat('S_', srcCats'); strcat('T_', predCats')];
yticks(1:(numel(srcCats)+numel(predCats))); yticklabels(yt);
xticks(1:length(topIdx)); xticklabels(FeatureNames(topIdx)); xtickangle(45);
title('类别均值对比（关键特征）: 源域 (S_) vs 目标域预测 (T_)', 'FontName','SimSun');
saveas(gcf, fullfile(plotFolder,'class_centroids_topfeat.png'));

%% ------------ 可视化：目标样本按预测标签的 PCA/t-SNE 展示（迁移结果可视化） ------------
fprintf('进行 t-SNE 可视化（源域真标签 vs 目标域预测）...\n');
if size(Xt_aligned,2) > numPC
    [coeffx,~,~] = pca([Xs_aligned; Xt_aligned]);
    Xt_vis = (Xt_aligned - mean([Xs_aligned; Xt_aligned])) * coeffx(:,1:numPC);
    Xs_vis = (Xs_aligned - mean([Xs_aligned; Xt_aligned])) * coeffx(:,1:numPC);
else
    Xt_vis = Xt_aligned; Xs_vis = Xs_aligned;
end

Y_tsne = tsne([Xs_vis; Xt_vis], 'NumDimensions',2, 'Perplexity', min(50,size(Xs_vis,1)+size(Xt_vis,1)-1));
Ns = size(Xs_vis,1);
figure('Units','normalized','Position',[0.05 0.05 0.8 0.6]);
subplot(1,2,1);
gscatter(Y_tsne(1:Ns,1), Y_tsne(1:Ns,2), cellstr(srcTable.WorkStatus), lines);
title('t-SNE：源域（真实标签）', 'FontName','SimSun');
axis tight;
subplot(1,2,2);
gscatter(Y_tsne(Ns+1:end,1), Y_tsne(Ns+1:end,2), finalLabels, lines);
title('t-SNE：目标域（预测标签）', 'FontName','SimSun');
saveas(gcf, fullfile(plotFolder,'tsne_source_target_pred.png'));

%% =========================== 辅助子函数===========================
function T = find_table_in_struct(S, preferName)
    % 查找结构体中第一个 table 类型变量，或优先使用指定名字
    T = [];
    if nargin>1 && isfield(S, preferName)
        v = S.(preferName);
        if istable(v), T = v; return; end
    end
    fn = fieldnames(S);
    for i = 1:numel(fn)
        v = S.(fn{i});
        if istable(v)
            T = v; return;
        end
    end
end

function Xs_new = coral_transform(Xs, Xt)
    epsv = 1e-6;
    mu_s = mean(Xs,1); mu_t = mean(Xt,1);
    Xs0 = bsxfun(@minus,Xs,mu_s);
    Xt0 = bsxfun(@minus,Xt,mu_t);
    Cs = cov(Xs0) + epsv*eye(size(Xs0,2));
    Ct = cov(Xt0) + epsv*eye(size(Xt0,2));
    [Us,Ds] = eig(Cs);
    [Ut,Dt] = eig(Ct);
    Ds = diag(max(diag(Ds), epsv));
    Dt = diag(max(diag(Dt), epsv));
    Cs_half_inv = Us * diag(1./sqrt(diag(Ds))) * Us';
    Ct_half = Ut * diag(sqrt(diag(Dt))) * Ut';
    Xs_new = (Xs0 * Cs_half_inv') * Ct_half' + mu_t;
end

function v = nanmedian(x)
    x = x(~isnan(x));
    if isempty(x), v = 0; else v = median(x); end
end
