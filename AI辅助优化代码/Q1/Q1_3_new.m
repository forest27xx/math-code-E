clc; clear; close all;
bearing_visualization_new()

function bearing_visualization_new()
%% ===================== 基本配置 =====================
% 数据集列表（与原始一致）
datasets = {
  struct('name','12kHz_DE_data','file','12kHz_DE_data.mat','sensors',{{'DE_time'}},'fs',12000),...
  struct('name','12kHz_FE_data','file','12kHz_FE_data.mat','sensors',{{'FE_time'}},'fs',12000),...
  struct('name','48kHz_DE_data','file','48kHz_DE_data.mat','sensors',{{'DE_time'}},'fs',48000),...
  struct('name','48kHz_Normal_data','file','48kHz_Normal_data.mat','sensors',{{'DE_time','FE_time'}},'fs',48000)
  };

% 输出目录
outDir = fullfile('visualization_results_new');
if ~exist(outDir,'dir'); mkdir(outDir); end

% 统一风格
style = defaultStyle();

% 轴承参数（来自题面，单位英寸；n=滚动体数，bd=滚动体直径，pd=节径）
% 用于理论故障频率线：BPFO/BPFI/BSF
bearingParams = struct();
bearingParams.DE = struct('n',9,'bd',0.3126,'pd',1.537);  % SKF6205（驱动端）
bearingParams.FE = struct('n',9,'bd',0.2656,'pd',1.122);  % SKF6203（风扇端）

%% ============ 循环各数据集：单样本多视角可视化 ============
for d = 1:numel(datasets)
  ds   = datasets{d};
  data = load(ds.file);
  formattedData = data.formattedData;
  
  % 每个工作状态随机抽1个样本（若样本很少则全取）
  states = unique(formattedData.WorkStatus);
  for si = 1:numel(states)
    st = states{si};
    rows = find(strcmp(formattedData.WorkStatus, st));
    if isempty(rows), continue; end
    if numel(rows) > 1
      rowPick = rows(randperm(numel(rows),1));
    else
      rowPick = rows;
    end
    
    sample = formattedData(rowPick,:);
    rpm    = double(sample.RPM(1));     % RPM
    fr     = rpm/60;                    % 旋转频率(Hz)
    
    % 针对所选样本的每个传感器，构建统一多视角面板
    for sen_i = 1:numel(ds.sensors)
      sensorName = ds.sensors{sen_i};
      if ~iscell(sample.(sensorName)) || isempty(sample.(sensorName){1})
        continue;
      end
      x = double(sample.(sensorName){1}(:));
      fs = ds.fs;
      
      % 截取前0.25 s，避免过密且统一尺度
      dur = min(0.25, numel(x)/fs);
      N   = floor(dur*fs);
      x   = x(1:N);
      
      % 计算包络/谱图/包络谱
      [t, xEnv] = envelopeHilbert(x, fs);
      [S,F,T]   = spectrogramNice(x, fs);
      [fEnv,PEnv] = envelopeSpectrum(x, fs);
      
      % 选择轴承参数（根据传感器位置）
      if contains(sensorName,'DE','IgnoreCase',true)
        bp = bearingParams.DE;
        tag = 'DE';
      elseif contains(sensorName,'FE','IgnoreCase',true)
        bp = bearingParams.FE;
        tag = 'FE';
      else
        % 未知位置默认用DE参数，仅作参考
        bp = bearingParams.DE;
        tag = 'UNKNOWN';
      end
      
      % 理论特征频率
      [BPFO,BPFI,BSF] = faultFreqs(bp, fr);
      
      % ============ 绘图 ============
      fig = figure('Color','w','Position',[100,100,1400,900]);
      tl  = tiledlayout(fig,3,1,'TileSpacing','compact','Padding','compact');
      
      % (1) 时域 + 希尔伯特包络
      nexttile(tl,1);
      plot((0:N-1)/fs, x, 'LineWidth',1.1,'Color',style.line1); hold on;
      plot(t, xEnv, 'LineWidth',1.2,'Color',style.line2);
      title(sprintf('%s | %s | %s', prettyName(ds.name), sensorName, labelState(st)), style.title{:});
      xlabel('时间 (s)',style.label{:}); ylabel('加速度 (g)',style.label{:});
      infoStr = sprintf('RPM=%d | 载荷=%d HP | 文件=%s', ...
        sample.RPM, sample.LoadHorsepower, strrep(sample.FileName{1},'_','-'));
      text(0.01,0.98,infoStr,'Units','normalized','VerticalAlignment','top', ...
        'BackgroundColor',style.infoBG,'Margin',3,'FontSize',10);
      grid on; set(gca,style.ax{:});
      
      % (2) 谱图
      nexttile(tl,2);
      imagesc(T, F, 20*log10(abs(S)+eps)); axis xy;
      xlabel('时间 (s)',style.label{:}); ylabel('频率 (Hz)',style.label{:});
      title('谱图 (STFT)',style.title{:});
      colormap(gca, style.cmap); colorbar; set(gca,style.ax{:});
      ylim([0, min(8000, fs/2)]); % 适当限制上限
      hold on;
      % 在谱图上叠加理论频率水平线
      for ff = [BPFO, BPFI, BSF, fr]
        yline(ff,'--','LineWidth',1.2,'Color',style.hl,'Alpha',0.9);
      end
      legend({'BPFO','BPFI','BSF','转频'},'Location','southoutside','Orientation','horizontal');
      
      %             % (3) 包络谱（对故障特征更敏感）
      %             nexttile(tl,3);
      %             plot(fEnv, PEnv, 'LineWidth',1.2,'Color',style.line3); hold on; grid on;
      %             xlabel('频率 (Hz)',style.label{:}); ylabel('幅值 (a.u.)',style.label{:});
      %             title('包络谱',style.title{:});
      %             set(gca,style.ax{:}); xlim([0, min(4000,fs/2)]);
      %             % 标注频率线
      %             plotFreqLine(BPFO, 'BPFO', style);
      %             plotFreqLine(BPFI, 'BPFI', style);
      %             plotFreqLine(BSF , 'BSF' , style);
      %             plotFreqLine(fr  , 'FR'  , style);
      
      % (4) 概览卡片（文本+小型指标）
      nexttile(tl,3);
      axis off;
      stats = quickStats(x);
      txt = {
        sprintf('\\bf数据集：\\rm %s', prettyName(ds.name))
        sprintf('\\bf传感器：\\rm %s', sensorName)
        sprintf('\\bf轴承位：\\rm %s', tag)
        sprintf('\\bf状态：\\rm %s', labelState(st))
        sprintf('\\bfRPM：\\rm %d (FR=%.2f Hz)', rpm, fr)
        sprintf('\\bfRMS：\\rm %.4f   \\bf峰-峰：\\rm %.4f', stats.rms, stats.p2p)
        sprintf('\\bf峭度：\\rm %.3f   \\bf偏度：\\rm %.3f', stats.kurt, stats.skew)
        sprintf('\\bf谱心：\\rm %.1f Hz  \\bf谱熵：\\rm %.3f', stats.specCentroid, stats.specEntropy)
        };
      text(0.02,0.95,txt,'Units','normalized','VerticalAlignment','top','FontSize',12);
      
      sgtitle(sprintf('轴承故障可视化（多视角） - %s', prettyName(ds.name)), style.sgtitle{:});
      
      % 保存
      baseName = sprintf('%s_%s_%s', ds.name, sensorName, st);
      saveAll(fig, outDir, baseName);
    end
  end
end

%% ============ 全量特征 -> t-SNE 聚类可视化 ============
% 说明：
% 1) 先把每条记录累积到 struct 数组 rows 中（字段类型统一：Dataset/Sensor 为 string，WorkStatus 最终转 categorical）
% 2) 最后一次性 struct2table(rows) 转表，避免逐行垂直拼接时的类型不一致
% 3) 特征矩阵标准化后做 t-SNE；若 t-SNE 不可用，自动回退到 PCA 前两维

rows = struct([]);  r = 0;
for d = 1:numel(datasets)
  ds   = datasets{d};
  data = load(ds.file);
  formattedData = data.formattedData;
  
  for i = 1:height(formattedData)
    % RPM / 转频
    rpm = double(formattedData.RPM(i));
    fr  = rpm/60;
    
    for sen_i = 1:numel(ds.sensors)
      sn = ds.sensors{sen_i};
      % 容错：有的表里对应传感器列是 cell，且可能为空
      if ~iscell(formattedData.(sn)) || isempty(formattedData.(sn){i})
        continue;
      end
      
      x = double(formattedData.(sn){i}(:));
      feats = extractFeats(x, ds.fs);  % 复用你前面定义的特征函数
      
      r = r + 1;
      rows(r).Dataset = string(ds.name);   %#ok<*AGROW>
      rows(r).Sensor  = string(sn);
      
      % 统一 WorkStatus：允许 cell / categorical / string / char
      ws = formattedData.WorkStatus(i);
      if iscell(ws), ws = ws{1}; end
      if iscategorical(ws), ws = string(ws); end
      if isstring(ws)
        ws = string(ws);
      else
        ws = string(ws); % 将 char 也转 string
      end
      rows(r).WorkStatus = ws;
      
      rows(r).RPM = rpm;
      rows(r).FR  = fr;
      
      % 合并数值特征
      fns = fieldnames(feats);
      for k = 1:numel(fns)
        rows(r).(fns{k}) = feats.(fns{k});
      end
    end
  end
end

% 若没有任何记录，给出空表并退出本段
if ~exist('rows','var') || isempty(rows)
  warning('没有有效样本可用于特征可视化。');
  featureTableAll = table();
  return;
end

% 一次性转表，统一类型
featureTableAll = struct2table(rows);

% 统一变量类型：字符串列、分类型
featureTableAll.Dataset    = string(featureTableAll.Dataset);
featureTableAll.Sensor     = string(featureTableAll.Sensor);
featureTableAll.WorkStatus = categorical(string(featureTableAll.WorkStatus));

% 组装特征矩阵（排除非数值列）
nonNumVars = {'Dataset','Sensor','WorkStatus'};
numVars = setdiff(featureTableAll.Properties.VariableNames, nonNumVars);
% 转 double，确保都是数值
X = table2array(varfun(@double, featureTableAll(:, numVars)));
% 缺失填充 + 标准化
X = fillmissing(X, 'constant', 0);
mu = mean(X,1);  sd = std(X,[],1);  sd(sd==0) = 1;
Xz = (X - mu) ./ sd;

% 运行 t-SNE（若不可用则回退 PCA）
try
  % 经验设定：Perplexity 不大于样本数/3，范围[5,50]
  px = min(50, max(5, floor(size(Xz,1)/3)));
  Y  = tsne(Xz, 'NumDimensions', 2, 'Perplexity', px, ...
    'Standardize', false, 'Distance', 'euclidean');
catch
  warning('t-SNE 不可用，回退到 PCA 的前两主成分。');
  [~, score] = pca(Xz);
  Y = score(:, 1:2);
end

% 绘图：按工况上色，按传感器描边形状
fig = figure('Color','w', 'Position', [100,100,1200,800]); hold on;
% 工况配色（与前文一致 OR/IR/B/N）
cmapWS = [0.85 0.33 0.10; 0.00 0.45 0.74; 0.49 0.18 0.56; 0.47 0.67 0.19];
wsCats = categories(featureTableAll.WorkStatus);
% 若工况种类少于4种，仅截取对应前几行颜色
cmapWS = cmapWS(1:min(numel(wsCats), size(cmapWS,1)), :);

gscatter(Y(:,1), Y(:,2), featureTableAll.WorkStatus, cmapWS, 'o', 7, 'on');

% 传感器形状描边
mkPool = {'s','d','^','v','>'};
senCats = categories(categorical(featureTableAll.Sensor));
for k = 1:numel(senCats)
  idx = featureTableAll.Sensor == senCats{k};
  scatter(Y(idx,1), Y(idx,2), 55, 'Marker', mkPool{1+mod(k-1,numel(mkPool))}, ...
    'MarkerEdgeColor', [0.2 0.2 0.2], 'MarkerFaceColor', 'none', 'LineWidth', 0.9);
end

grid on; box on;
xlabel('Embedding 1');
ylabel('Embedding 2');
title('t-SNE 特征嵌入（按工况上色、按传感器描边）', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location','bestoutside');

% 保存图片与导出特征表
if ~exist('outDir','var') || isempty(outDir)
  outDir = fullfile('visualization_results_new');
  if ~exist(outDir, 'dir'); mkdir(outDir); end
end
if exist('saveAll','file')
  saveAll(fig, outDir, 'tsne_features');
else
  exportgraphics(fig, fullfile(outDir, 'tsne_features.png'), 'Resolution', 180);
end

try
  writetable(featureTableAll, fullfile(outDir, 'features_all.csv'));
catch ME
  warning('导出 features_all.csv 失败：%s', E.message);
end

%% ============ 各状态 RMS 统计：箱线 + 雨点散点 ============
fig = figure('Color','w','Position',[100,100,1200,800]);
tiledlayout(2,2,'TileSpacing','compact','Padding','compact');
dsNames = unique(featureTableAll.Dataset,'stable');
for i=1:min(4,numel(dsNames))
  nexttile;
  subT = featureTableAll(strcmp(featureTableAll.Dataset, dsNames{i}), :);
  boxchart(categorical(subT.WorkStatus), subT.rms, 'BoxFaceAlpha',0.25); hold on;
  swarmchart(double(categorical(subT.WorkStatus))+0.05*(rand(height(subT),1)-0.5), ...
    subT.rms, 20, [0.2 0.5 0.9],'filled','MarkerFaceAlpha',0.6);
  title(sprintf('%s - RMS 分布', prettyName(dsNames{i})), 'FontSize',12,'FontWeight','bold');
  xlabel('状态'); ylabel('RMS'); grid on; set(gca,'Box','on','LineWidth',1);
end
sgtitle('各数据集工况RMS统计（箱线 + 雨点散点）','FontSize',15,'FontWeight','bold');
saveAll(fig, outDir, 'rms_box_swarm');

fprintf('\n全部可视化已输出到：%s\n', outDir);

end % ====== 主函数结束 ======

%% ===================== 工具函数区 =====================
function style = defaultStyle()
style.cmap  = turbo(256);
style.line1 = [0.20 0.20 0.20];
style.line2 = [0.00 0.45 0.74];
style.line3 = [0.85 0.33 0.10];
style.hl    = [0.10 0.10 0.10];

style.title   = {'FontSize',12,'FontWeight','bold'};
style.sgtitle = {'FontSize',15,'FontWeight','bold'};
style.label   = {'FontSize',10};
style.ax      = {'LineWidth',1.1,'Box','on','FontName','Microsoft YaHei'};
style.infoBG  = [1 1 1 0.85]; % 带透明的白底文本框
end

function nm = prettyName(nm)
nm = strrep(nm,'_','-');
end

function s = labelState(code)
switch upper(code)
  case 'OR', s = '外圈故障(OR)';
  case 'IR', s = '内圈故障(IR)';
  case 'B',  s = '滚动体故障(B)';
  case 'N',  s = '正常(N)';
  otherwise, s = code;
end
end

function [t, env] = envelopeHilbert(x, fs)
x = x - mean(x);
env = abs(hilbert(x));
t   = (0:numel(x)-1)/fs;
end

function [S,F,T] = spectrogramNice(x, fs)
x = x - mean(x);
win    = hann(round(0.04*fs)); % 40ms窗
nover  = round(0.75*numel(win));
nfft   = 2^nextpow2(max(1024, numel(win)));
[S,F,T] = spectrogram(x, win, nover, nfft, fs, 'yaxis');
end

function [f, P] = envelopeSpectrum(x, fs)
% 带通+包络后做功率谱 -> 对周期性冲击更敏感
x = x - mean(x);
% 选取中频段以压制低频趋势与高频噪声（可按需调整）
d = designfilt('bandpassiir','FilterOrder',4,'HalfPowerFrequency1',50,'HalfPowerFrequency2',fs/4, ...
  'SampleRate',fs);
y = filtfilt(d, x);
env = abs(hilbert(y));
nfft = 2^nextpow2(numel(env));
[P,f] = periodogram(env,[],nfft,fs);
end

function [BPFO,BPFI,BSF] = faultFreqs(bp, fr)
% 经典公式（题面参数：n, bd, pd；fr=转频）
% BPFO = n*fr/2 * (1 - bd/pd * cos(theta))，theta≈0
% BPFI = n*fr/2 * (1 + bd/pd * cos(theta))
% BSF  = pd/(2*bd) * fr * (1 - (bd/pd)^2 * cos(theta)^2)
% 这里令 cos(theta)=1 做近似
n  = bp.n; bd = bp.bd; pd = bp.pd;
BPFO = n*fr/2 * (1 - bd/pd);
BPFI = n*fr/2 * (1 + bd/pd);
BSF  = pd/(2*bd) * fr * (1 - (bd/pd)^2);
end

function plotFreqLine(f0, lab, style)
xline(f0,'--','Color',style.hl,'LineWidth',1.15);
yl = ylim; text(f0, yl(2), ['  ',lab], 'Rotation',90,'VerticalAlignment','top', ...
  'FontSize',9,'Color',style.hl,'BackgroundColor',[1 1 1 0.7]);
end

function saveAll(fig, outDir, baseName)
if ~exist(outDir,'dir'); mkdir(outDir); end
png = fullfile(outDir, [baseName,'.png']);
svg = fullfile(outDir, [baseName,'.svg']);
figf= fullfile(outDir, [baseName,'.fig']);
exportgraphics(fig, png, 'Resolution', 180, 'BackgroundColor','white');
try
  exportgraphics(fig, svg, 'BackgroundColor','white');
catch
  % 某些版本无SVG导出支持，可忽略
end
savefig(fig, figf);
fprintf('Saved: %s | %s | %s\n', png, svg, figf);
end

function s = quickStats(x)
s.rms   = rms(x);
s.kurt  = kurtosis(x);
s.skew  = skewness(x);
s.p2p   = max(x)-min(x);
% 频谱统计
nfft = 2^nextpow2(numel(x));
[Pxx,F] = periodogram(x,[],nfft,1); % 归一化频轴，后面再换回Hz
Pxx = Pxx/sum(Pxx+eps);
s.specEntropy  = -sum(Pxx.*log(Pxx+eps));
% 频谱质心（用真实Hz重新计算）
[Pxx2,F2] = periodogram(x,[],nfft,'onesided',[],[]);
F2 = F2; % Hz
s.specCentroid = sum(F2(:).*Pxx2(:))/sum(Pxx2(:)+eps);
end

function feats = extractFeats(x, fs)
x = x - mean(x);
feats.rms  = rms(x);
feats.kurt = kurtosis(x);
feats.skew = skewness(x);
feats.cf   = max(abs(x))/(rms(x)+eps);     % 峰值因子
feats.p2p  = peak2peak(x);

% 频域与谱熵
nfft = 2^nextpow2(numel(x));
[Pxx,F] = periodogram(x,[],nfft,fs);
Pxx = Pxx + eps;
Pn  = Pxx/sum(Pxx);
feats.specEntropy  = -sum(Pn.*log(Pn));
feats.specCentroid = sum(F(:).*Pn(:));

% 带通-包络后的能量占比（包络敏感度）
d = designfilt('bandpassiir','FilterOrder',4,'HalfPowerFrequency1',50,'HalfPowerFrequency2',fs/4,'SampleRate',fs);
y = filtfilt(d,x);
env = abs(hilbert(y));
feats.envRMS = rms(env);
feats.envP2P = peak2peak(env);
end
