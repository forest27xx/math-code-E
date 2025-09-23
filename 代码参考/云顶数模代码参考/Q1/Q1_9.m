clc; clear; close all;
load('SourceDomain_Feature.mat')
visualize_FeatureTable(SourceDomain_Feature, 'saveDir','fig_out', 'topK',8, 'useTSNE',true, 'dpi',300);
function visualize_FeatureTable(FeatureTable, varargin)
% 输入:
%   FeatureTable: 含数值特征列 + 辅助列 {FaultSize, WorkStatus, RPM, LoadHorsepower}
% Name-Value:
%   'saveDir'  : 导出目录，默认 'fig_export'
%   'topK'     : 重点展示的前K个判别特征，默认 8
%   'useTSNE'  : 是否绘制 t-SNE (无并行/小样本建议 false)，默认 false
%   'dpi'      : 导出分辨率，默认 300
%
% 生成图：
%   (1) 相关性热图（皮尔逊）
%   (2) 特征可分性排行（单因素ANOVA F分数）
%   (3) 前K特征的箱线+抖动散点（按 WorkStatus 分组）
%   (4) PCA 二维可视化（可选 t-SNE）
%   (5) 机理特征分组（BPFO/BPFI/BSF/FTF）均值±置信区间
%   (6) 层次聚类热图（样本×特征，按类标着色）
% -------------------- 参数与准备 --------------------
p = inputParser;
p.addParameter('saveDir','fig_export',@ischar);
p.addParameter('topK',8,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('useTSNE',false,@islogical);
p.addParameter('dpi',300,@(x)isnumeric(x)&&isscalar(x)&&x>=150);
p.parse(varargin{:});
opt = p.Results;

if ~exist(opt.saveDir,'dir'), mkdir(opt.saveDir); end
rng(42);  % 固定随机种子

% 提取数值特征列与标签
auxCols = {'FaultSize','WorkStatus','RPM','LoadHorsepower'};
numVars = setdiff(FeatureTable.Properties.VariableNames, auxCols, 'stable');
X = table2array(FeatureTable(:, numVars));
labels = FeatureTable.WorkStatus;
if ~iscategorical(labels), labels = categorical(labels); end

% 统一风格
set(groot, 'defaultAxesFontName','宋体', ...
           'defaultTextFontName','宋体', ...
           'defaultAxesFontSize',11, ...
           'defaultLineLineWidth',1.3, ...
           'defaultAxesLineWidth',0.9, ...
           'defaultFigureColor','w');

% 缺失处理 + 标准化（列zscore）
X = fillmissing(X,'linear',2,'EndValues','nearest');
mu = mean(X,1,'omitnan'); sg = std(X,0,1,'omitnan'); sg(sg==0)=1;
Xz = (X - mu) ./ sg;

% 颜色映射
cmap = turbo(256);
classNames = categories(labels);
Kc = numel(classNames);
clsMap = lines(max(Kc,7));

% -------------------- (1) 相关性热图 --------------------
try
    R = corr(Xz,'Rows','pairwise','Type','Pearson');
catch
    % 若维度太高导致内存问题，可随机子采样特征
    idxSub = round(linspace(1,size(Xz,2),min(120,size(Xz,2))));
    R = corr(Xz(:,idxSub),'Rows','pairwise','Type','Pearson');
    numVars = numVars(idxSub);
end

f1 = figure('Position',[80 80 1050 850]);
tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
ax = nexttile;
imagesc(R); axis image;
colormap(ax, redblue()); caxis([-1 1]);
cb = colorbar; cb.Label.String = 'Pearson r';
title('特征相关性热图');
xticks(1:numel(numVars)); yticks(1:numel(numVars));
set(ax,'XTickLabel',wraplabs(numVars,14),'YTickLabel',wraplabs(numVars,14), ...
       'TickLabelInterpreter','none','XAxisLocation','top');
export_figure(f1, fullfile(opt.saveDir,'corr_heatmap.png'), opt.dpi);

% -------------------- (2) 特征可分性排行（ANOVA F分数） --------------------
Fscore = nan(1, size(Xz,2));
pval   = nan(1, size(Xz,2));
for j=1:size(Xz,2)
    % 单因素ANOVA（按 WorkStatus），输出F统计量
    try
        p = anova1(Xz(:,j), labels, 'off');
        pval(j) = p;
        % 近似F：用组间/组内方差比（简洁稳健）
        Fscore(j) = between_within_F(Xz(:,j), labels);
    catch
        Fscore(j) = NaN; pval(j) = NaN;
    end
end
[~, ord] = sort(Fscore, 'descend', 'MissingPlacement','last');
topK = min(opt.topK, numel(ord));
topIdx = ord(1:topK);

f2 = figure('Position',[120 120 900 450]);
tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
bar(Fscore(ord(1:min(30,end))));
hold on;
yline(nanmedian(Fscore),'--','Median','LabelVerticalAlignment','bottom');
hold off; 
grid on;
set(gca,'XTick',1:min(30,length(Fscore)), 'XTickLabel',wraplabs(numVars(ord(1:min(30,end))),18), ...
    'XTickLabelRotation',45);
ylabel('ANOVA F-score (higher = more discriminative)');
title('特征可分性排行（前30）');
export_figure(f2, fullfile(opt.saveDir,'feature_rank_Fscore.png'), opt.dpi);

% -------------------- (3) 前K特征：箱线+抖动散点 --------------------
f3 = figure('Position',[100 100 1200 700]);
tiledlayout(ceil(topK/2),2,'TileSpacing','compact','Padding','compact');
for k = 1:topK
    ax = nexttile; hold on;
    % 箱线图（新版本 boxchart；老版本可用 boxplot）
    boxchart(labels, Xz(:,topIdx(k)),'BoxFaceAlpha',0.25,'MarkerStyle','none');
    % 抖动散点
    for ci = 1:Kc
        sel = labels==classNames{ci};
        swarmchart(ci*ones(sum(sel),1), Xz(sel,topIdx(k)), 12, clsMap(ci,:), 'filled', 'MarkerFaceAlpha',0.7);
    end
    yline(0,':');
    grid on; hold off;
    title(sprintf('%s  (p=%.2g)', numVars{topIdx(k)}, pval(topIdx(k))));
    xlabel('WorkStatus'); ylabel('Z-scored value');
end
export_figure(f3, fullfile(opt.saveDir,'topK_box_scatter.png'), opt.dpi);

% -------------------- (4) PCA / t-SNE 可视化 --------------------
[coeff,score,~,~,expl] = pca(Xz, 'Algorithm','svd', 'Centered',true);
f4 = figure('Position',[90 90 950 420]);
tiledlayout(1,2,'TileSpacing','compact','Padding','compact');

% PCA
ax1 = nexttile; hold on;
for ci=1:Kc
    sel = labels==classNames{ci};
    scatter(score(sel,1), score(sel,2), 24, clsMap(ci,:), 'filled','MarkerFaceAlpha',0.85);
end
hold off; grid on; axis equal;
xlabel(sprintf('PC1 (%.1f%%)', expl(1)));
ylabel(sprintf('PC2 (%.1f%%)', expl(2)));
title('PCA 可视化');
legend(classNames,'Location','bestoutside','NumColumns',1);

% t-SNE（可选）
ax2 = nexttile;
if opt.useTSNE
    Y = tsne(Xz, 'Algorithm','barneshut','NumDimensions',2,'Perplexity',min(30,round(size(Xz,1)/3)), ...
        'Standardize',false);
    hold(ax2,'on');
    for ci=1:Kc
        sel = labels==classNames{ci};
        scatter(ax2, Y(sel,1), Y(sel,2), 24, clsMap(ci,:), 'filled','MarkerFaceAlpha',0.85);
    end
    grid on; axis equal; hold(ax2,'off');
    title(ax2,'t-SNE 可视化');
    xlabel('tSNE-1'); ylabel('tSNE-2');
else
    text(ax2,0.5,0.5,'(未启用 t-SNE)','HorizontalAlignment','center');
    axis off;
end
export_figure(f4, fullfile(opt.saveDir,'pca_tsne.png'), opt.dpi);

% -------------------- (5) 机理特征分组条形图（均值±95%CI） --------------------
% 自动收集 BPFO/BPFI/BSF/FTF 相关特征
grpNames = {'BPFO','BPFI','BSF','FTF'};
groupSets = cellfun(@(g) contains(numVars, ['_',g,'_']), grpNames, 'uni',0);

f5 = figure('Position',[100 100 980 780]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
for gi=1:numel(grpNames)
    ax = nexttile; hold(ax,'on');
    idxG = find(groupSets{gi});
    if isempty(idxG)
        text(0.5,0.5,['No features for ',grpNames{gi}],'HorizontalAlignment','center'); axis off; continue;
    end
    % 每类的均值与95%CI（按样本均值的置信区间）
    M = nan(Kc,1); CI = nan(Kc,1);
    for ci=1:Kc
        sel = labels==classNames{ci};
        vals = mean(Xz(sel, idxG), 2,'omitnan'); % 该组特征的样本均值
        M(ci)  = mean(vals,'omitnan');
        s      = std(vals,'omitnan');
        n      = sum(~isnan(vals));
        CI(ci) = 1.96 * s / max(sqrt(n),1);
    end
    b = bar(1:Kc, M, 'FaceColor','flat');
    for ci=1:Kc, b.CData(ci,:) = clsMap(ci,:); end
    errorbar(1:Kc, M, CI, 'k','LineStyle','none','CapSize',6,'LineWidth',1);
    grid on; xlim([0.4 Kc+0.6]);
    set(ax,'XTick',1:Kc,'XTickLabel',classNames);
    ylabel('Z-scored (mean of group features)');
    title(['机理组: ', grpNames{gi}]);
    hold(ax,'off');
end
export_figure(f5, fullfile(opt.saveDir,'mechanism_groups_bar.png'), opt.dpi);

% -------------------- (6) 层次聚类热图（样本×特征） --------------------
% 选取可分性Top 80（或少于80）作为展示，避免热图过密
Mmax = min(80, size(Xz,2));
sel80 = ord(1:Mmax);
Xsub  = Xz(:, sel80);

% 对样本按标签分块排序，增强视觉可读性
[~, labOrd] = sort(labels);
XsubOrd = Xsub(labOrd, :);
labOrdCat = labels(labOrd);

f6 = figure('Position',[60 60 1150 780]);
tiledlayout(1,1,'TileSpacing','compact','Padding','compact');
ax = nexttile;
imagesc(XsubOrd); colormap(ax, parula(256));
colorbar; title('层次聚类热图（按类分块）'); grid on;
set(ax,'XTick',1:Mmax,'XTickLabel',wraplabs(numVars(sel80),16),'XTickLabelRotation',45);
xlabel('Features (Top by F-score)'); ylabel('Samples (sorted by WorkStatus)');

% 在左侧绘制一个窄色带标注类
axes('Position',[0.06 0.12 0.01 0.76]); 
imagesc(double(labOrdCat)); colormap(lines(max(Kc,7)));
set(gca,'XTick',[],'YTick',[]); title('Class');
export_figure(f6, fullfile(opt.saveDir,'cluster_heatmap.png'), opt.dpi);

fprintf('\n可视化完成。图像已导出到：%s\n', opt.saveDir);

end % === 主函数结束 ===


% -------------------- 辅助：F统计量近似（稳健、无需工具箱） --------------------
function F = between_within_F(x, ycat)
% x: 数值向量; ycat: 分类标签（categorical）
x = x(:); 
grp = categories(ycat);
ng = numel(grp);
mu = mean(x,'omitnan');
SSb = 0; SSw = 0; nb = 0; nw = 0;
for i=1:ng
    sel = ycat==grp{i};
    xi = x(sel);
    ni = sum(~isnan(xi));
    if ni<2, continue; end
    mui = mean(xi,'omitnan');
    SSb = SSb + ni*(mui - mu)^2;
    SSw = SSw + nansum((xi - mui).^2);
end
db = max(ng-1,1);
dw = max(numel(x(~isnan(x)))-ng,1);
F = (SSb/db) / max(SSw/dw, eps);
end

% -------------------- 辅助：导出高分辨率 --------------------
function export_figure(fig, filepath, dpi)
try
    exportgraphics(fig, filepath, 'Resolution',dpi, 'BackgroundColor','white');
catch
    % 旧版本回退
    print(fig, filepath(1:end-4), '-dpng', sprintf('-r%d',dpi));
end
end

% -------------------- 辅助：标签换行 --------------------
function labs = wraplabs(names, maxChars)
names = string(names);
labs = arrayfun(@(s) wrapOne(s,maxChars), names, 'uni',0);
end
function s = wrapOne(str, maxChars)
w = char(str);
if numel(w)<=maxChars, s = w; return; end
breaks = sort([round(linspace(1,numel(w),ceil(numel(w)/maxChars)+1)), numel(w)+1]);
parts = arrayfun(@(k) w(breaks(k):breaks(k+1)-1), 1:numel(breaks)-1, 'uni',0);
s = strjoin(strtrim(parts), '\n');
end

% -------------------- 辅助：对称红蓝色图 --------------------
function cm = redblue()
n = 256;
r = [(0:n/2-1)/(n/2), ones(1,n/2)];
g = [(0:n/2-1)/(n/2), (n/2-1:-1:0)/(n/2)];
b = [ones(1,n/2), (n/2-1:-1:0)/(n/2)];
cm = [r(:), g(:), b(:)];
end
