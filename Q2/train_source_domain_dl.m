function results = train_source_domain_dl(FeatureTable, varargin)
% 源域故障诊断

%% ---------- 参数 ----------
p = inputParser;
p.addParameter('TestRatio',0.2,@(x)x>0&&x<1);
p.addParameter('MiniBatchSize',512,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('MaxEpochs',40,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('LR',3e-3,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('WeightDecay',1e-4,@(x)isnumeric(x)&&isscalar(x)&&x>=0);
p.addParameter('LabelSmoothing',0.05,@(x)isnumeric(x)&&x>=0&&x<0.5);
p.addParameter('AlphaReg',0.25,@(x)isnumeric(x)&&isscalar(x)&&x>=0);
p.addParameter('EarlyStopPatience',6,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('MaxTrainSeconds',inf,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('Seed',42,@(x)isnumeric(x));
p.parse(varargin{:});
opt = p.Results;

rng(opt.Seed);

useGPU = canUseGPU; % 如果有GPU，自动启用
toDevice = @(x) i_toDevice(x, useGPU); % 工具函数：放到GPU（或保持CPU）

%% ---------- 拆分输入/标签 ----------
assert(istable(FeatureTable), '输入必须是 table');
vars = FeatureTable.Properties.VariableNames;
inputVars = setdiff(vars, {'FaultSize','WorkStatus'}, 'stable');

% 仅保留数值（非数值转编码）
Xtbl = FeatureTable(:, inputVars);
k = 1;
while k <= width(Xtbl)
    v = Xtbl{:,k};
    if isnumeric(v)
        k = k+1; continue;
    end
    if iscellstr(v) || isstring(v) || iscategorical(v)
        Xtbl.(k) = double(categorical(v));
        k = k+1;
    else
        warning('列 %s 非数值，已删除。', Xtbl.Properties.VariableNames{k});
        Xtbl(:,k) = [];
        inputVars = Xtbl.Properties.VariableNames;
    end
end
X = table2array(Xtbl);

Y = FeatureTable.WorkStatus;
if ~iscategorical(Y), Y = categorical(Y); end
classNames = categories(Y);
numClasses = numel(classNames);
[~, Yidx] = ismember(Y, categorical(classNames)); % 1..C

S = double(FeatureTable.FaultSize);
S(isnan(S)) = 0;

%% ---------- 分层划分 + 标准化 ----------
cv = cvpartition(Y,'Holdout',opt.TestRatio);
trIdx = training(cv); teIdx = test(cv);

Xtr = X(trIdx,:); Xte = X(teIdx,:);
Ytr = Y(trIdx);  Yte = Y(teIdx);
Ytr_idx = Yidx(trIdx); Yte_idx = Yidx(teIdx);
Str = S(trIdx); Ste = S(teIdx);

mu = mean(Xtr,1,'omitnan'); sg = std(Xtr,0,1,'omitnan'); sg(sg==0)=1;
Xtr = (Xtr - mu) ./ sg;
Xte = (Xte - mu) ./ sg;

counts = countcats(Ytr);
classWeights = sum(counts) ./ max(counts,1);
classWeights = classWeights / mean(classWeights);

%% ---------- 迷你批 ----------
mb = opt.MiniBatchSize;
dsTrain = i_make_minibatches(Xtr, Ytr_idx, Str, mb, true);
dsVal   = i_make_minibatches(Xte, Yte_idx, Ste, mb, false);

%% ---------- 网络结构 ----------
numFeat = size(Xtr,2);

layersShared = [
    featureInputLayer(numFeat, 'Name','in')
    fullyConnectedLayer(128,'Name','fc1','WeightsInitializer','he')
    batchNormalizationLayer('Name','bn1')
    reluLayer('Name','relu1')
    dropoutLayer(0.2,'Name','drop1')

    fullyConnectedLayer(64,'Name','fc2','WeightsInitializer','he')
    batchNormalizationLayer('Name','bn2')
    reluLayer('Name','relu2')
    dropoutLayer(0.2,'Name','drop2')

    fullyConnectedLayer(32,'Name','fc3','WeightsInitializer','he')
    batchNormalizationLayer('Name','bn3')
    reluLayer('Name','relu3')
];

layersCls = [
    fullyConnectedLayer(32,'Name','fc_cls1','WeightsInitializer','he')
    reluLayer('Name','relu_cls1')
    fullyConnectedLayer(numClasses,'Name','fc_logits')
    softmaxLayer('Name','softmax')  % 仅绘图占位；训练时手动 softmax
];

layersReg = [
    fullyConnectedLayer(16,'Name','fc_reg1','WeightsInitializer','he')
    reluLayer('Name','relu_reg1')
    fullyConnectedLayer(1,'Name','fc_out')
];

% 正确的 layerGraph 拼装方式（两次 addLayers 都带上 lgraph）
lgraph = layerGraph(layersShared);
lgraph = addLayers(lgraph, layersCls);
lgraph = addLayers(lgraph, layersReg);

% 连接共享骨干到两个分支
lgraph = connectLayers(lgraph, 'relu3', 'fc_cls1');
lgraph = connectLayers(lgraph, 'relu3', 'fc_reg1');

% 构建 dlnetwork
net = dlnetwork(lgraph);


%% ---------- 训练设置 ----------
numItersPerEpoch = ceil(size(Xtr,1)/mb);
maxEpochs = opt.MaxEpochs;
baseLR = opt.LR;

bestVal = -inf; bestNet = net; pat = 0;
hist.trainLoss = []; hist.valAcc = []; hist.valF1 = []; hist.lr = [];

gpuTag = '';
if useGPU
    gpuTag = ' (GPU)';   % 注意用单引号，字符型
end
fprintf('Start training: %d epochs, batch=%d, features=%d, classes=%d%s\n', ...
    maxEpochs, mb, numFeat, numClasses, gpuTag);

tStartAll = tic;

%% ---------- 训练循环（带进度条+ETA） ----------
for epoch = 1:maxEpochs
    dsTrain.reset();
    it = 0; runningLoss = 0;
    curLR = i_cosineLR(baseLR, epoch-1, maxEpochs);
    hist.lr(end+1) = curLR;

    h = waitbar(0, sprintf('Epoch %d/%d | LR=%.3g', epoch, maxEpochs, curLR));
    tBatch = tic; ema = []; % 批次时间的指数滑动均值

    while dsTrain.hasdata()
        it = it + 1;
        [Xb, Yb, Sb] = dsTrain.next();
        B = size(Xb,1);

        dlX = dlarray(single(Xb'), 'CB');  dlX = toDevice(dlX);
        % one-hot C×B（手写）
        I = eye(numClasses,'single');
        Yoh = I(double(Yb), :)'; 
        if opt.LabelSmoothing>0
            Yoh = Yoh*(1 - opt.LabelSmoothing) + (opt.LabelSmoothing/numClasses);
        end
        dlY = dlarray(Yoh);                dlY = toDevice(dlY);
        dlS = dlarray(single(Sb'));        dlS = toDevice(dlS);

        [loss, grads] = dlfeval(@i_modelGradients, net, dlX, dlY, dlS, ...
            single(classWeights(:)), opt.AlphaReg, opt.WeightDecay);

        runningLoss = runningLoss + double(gather(extractdata(loss)));

        net = i_adamw_step(net, grads, curLR, opt.WeightDecay, epoch*numItersPerEpoch + it);

        % 进度条 & ETA
        dt = toc(tBatch); tBatch = tic;
        if isempty(ema), ema = dt; else, ema = 0.9*ema + 0.1*dt; end
        rem = ema*(numItersPerEpoch - it);
        waitbar(it/numItersPerEpoch, h, ...
            sprintf('Epoch %d/%d | Batch %d/%d | ETA %.1fs | Loss %.4f', ...
            epoch, maxEpochs, it, numItersPerEpoch, rem, runningLoss/max(1,it)));

        % 全局时间上限
        if toc(tStartAll) > opt.MaxTrainSeconds
            close(h);
            fprintf('达到 MaxTrainSeconds=%.0fs，提前停止训练。\n', opt.MaxTrainSeconds);
            break;
        end
    end
    if isvalid(h), close(h); end
    if toc(tStartAll) > opt.MaxTrainSeconds, break; end

    % 验证
    [valAcc, valF1] = i_evaluate_cls(net, dsVal, numClasses, toDevice);
    hist.trainLoss(end+1) = runningLoss / max(1,it);
    hist.valAcc(end+1)    = valAcc;
    hist.valF1(end+1)     = valF1;

    fprintf('Epoch %3d/%3d | loss=%.4f | valAcc=%.2f%% | valF1=%.3f | lr=%.4g | elapsed=%.1fs\n', ...
        epoch, maxEpochs, hist.trainLoss(end), 100*valAcc, valF1, curLR, toc(tStartAll));

    % 早停
    if valF1 > bestVal
        bestVal = valF1; bestNet = net; pat = 0;
    else
        pat = pat + 1;
        if pat >= opt.EarlyStopPatience
            fprintf('Early stopping at epoch %d (best macro-F1=%.3f)\n', epoch, bestVal);
            break;
        end
    end
end

net = bestNet;

%% ---------- 最终评估 ----------
[acc, macroF1, microF1, yTrue, yPred, yProb] = i_final_eval(net, dsVal, numClasses, toDevice);

set(groot, 'defaultAxesFontName','宋体', ...
           'defaultTextFontName','宋体', ...
           'defaultAxesFontSize',11, ...
           'defaultLineLineWidth',1.6, ...
           'defaultAxesLineWidth',1.0, ...
           'defaultFigureColor','w');

%% ================== 1) 混淆矩阵 ==================
figure('Color','w','Position',[100 100 680 560]);
cm = confusionchart(categorical(yTrue), categorical(yPred), ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized', ...
    'Normalization','row-normalized');

% 配色与风格
% colormap(cm, parula(256));  % 为图表设置颜色映射
cm.FontName = '宋体';
cm.FontSize = 11;
cm.Title = sprintf('Confusion Matrix (Acc = %.2f%%, Macro-F1 = %.3f)', 100*acc, macroF1);
cm.XLabel = 'Predicted Class';
cm.YLabel = 'True Class';
%% ================== 2) One-vs-Rest ROC==================
figure('Color','w','Position',[120 120 680 560]); 
hold on; box on;
AUCs = zeros(1, numClasses);
rocH = gobjects(1,numClasses);

% 使用更清晰的色序（lines），若需灰度打印可改为 gray
ax = gca;
co = lines(max(numClasses,7));
colororder(ax, co);

for c = 1:numClasses
    yt = (yTrue == c);                 % 一对其余
    [Xroc, Yroc, ~, AUC] = perfcurve(double(yt), yProb(:,c), 1);
    rocH(c) = plot(Xroc, Yroc, 'LineWidth', 2.0);
    AUCs(c) = AUC;
end

% 参考对角线
plot([0 1],[0 1],'k--','LineWidth',1.0,'HandleVisibility','off');

% 轴与网格
xlim([0 1]); ylim([0 1]);
grid on; ax.GridAlpha = 0.2; ax.GridLineStyle = ':';
axis square;

% 轴标签与标题
xlabel('False Positive Rate');
ylabel('True Positive Rate');
title('One-vs-Rest ROC Curves');

% 用 arrayfun 生成等长 legend 项，避免 string/strcat 尺寸不一致
legStr = arrayfun(@(i) sprintf('%s (AUC=%.3f)', string(classNames(i)), AUCs(i)), ...
                  1:numClasses, 'UniformOutput', false);
legend(rocH, legStr, 'Location','southeast', 'Box','off');
exportgraphics(gcf, 'confusion_matrix.png', 'Resolution', 300, 'BackgroundColor','white');
% 在图角落标注总体指标
txt = sprintf('Acc=%.2f%%   Macro-F1=%.3f', 100*acc, macroF1);
text(0.02, 0.05, txt, 'Units','normalized','FontSize',10, ...
     'BackgroundColor','w','Margin',3,'EdgeColor',[0.8 0.8 0.8]);

results = struct();
results.TrainHistory = hist;
results.Test = struct('Accuracy',acc,'MacroF1',macroF1,'MicroF1',microF1, ...
                      'yTrue',yTrue,'yPred',yPred,'yProb',yProb, ...
                      'ClassNames',{classNames}, 'AUC',AUCs);
results.Preprocess = struct('mu',mu,'sigma',sg,'inputVars',{inputVars});
results.Net = net;
results.UsedGPU = useGPU;
end

%% ==================== 辅助函数 ====================
function ds = i_make_minibatches(X, Yidx, S, mb, doShuffle)
% 生成一个“可迭代”的迷你批数据集对象（基于嵌套函数，状态可变）
N = size(X,1);
idx = (1:N)';
if doShuffle, idx = idx(randperm(N)); end
X = X(idx,:); Yidx = Yidx(idx); S = S(idx);

numB = ceil(N/mb);
Batches = cell(numB,1);
for i = 1:numB
    lo = (i-1)*mb + 1; hi = min(i*mb, N);
    Batches{i} = { single(X(lo:hi,:)), int32(Yidx(lo:hi)), single(S(lo:hi)) };
end

cur = 0;                     % 当前批次指针（闭包变量，由嵌套函数更新）
numBatches = numel(Batches); % 总批次数（闭包变量）

    function tf = hasdata()
        tf = (cur < numBatches);
    end

    function reset()
        cur = 0;
    end

    function [Xb, Yb, Sb] = next()
        cur = cur + 1;
        b = Batches{cur};    % 这是一个 1x3 的 cell
        Xb = b{1};           % 返回为 3 个独立输出，和 [Xb,Yb,Sb]=... 对齐
        Yb = b{2};
        Sb = b{3};
    end

% 暴露三个方法句柄
ds.hasdata = @hasdata;
ds.reset   = @reset;
ds.next    = @next;
end

function varargout = i_nextBatch(ds, oldnext)
ds.i = ds.i + 1;
[varargout{1:nargout}] = oldnext();
end

function [loss, grads] = i_modelGradients(net, dlX, dlY, dlS, classWeights, alphaReg, weightDecay)
[logits, predS] = forward(net, dlX, 'Outputs', {'fc_logits','fc_out'}); % logits:[C,B], predS:[1,B]
P = softmax(logits);                       % [C,B]
cw = dlarray(classWeights(:));             % [C,1]
ce = mean( -sum( (dlY .* log(max(P,eps))) .* cw, 1 ) );

delta = 0.02;
diff  = predS - dlS;                       % [1,B]
absd  = abs(diff);
huber = mean( (absd<=delta).*0.5.*(diff.^2) + (absd>delta).*(delta.*absd - 0.5*delta^2) );

L2 = i_l2norm(net);
loss = ce + alphaReg*huber + weightDecay*L2;

grads = dlgradient(loss, net.Learnables);
end

function val = i_l2norm(net)
val = 0;
L = net.Learnables;
for i = 1:size(L,1)
    if contains(L.Parameter(i),'Weights')
        W = L.Value{i};
        val = val + sum(W(:).^2);
    end
end
end

function net = i_adamw_step(net, grads, lr, weightDecay, t)
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
persistent m v
if isempty(m)
    m = cell(size(grads.Value)); v = cell(size(grads.Value));
    for i=1:numel(m), m{i}=0; v{i}=0; end
end
L = net.Learnables;
for i = 1:size(L,1)
    g = grads.Value{i}; if isempty(g), continue; end
    m{i} = beta1*m{i} + (1-beta1)*g;
    v{i} = beta2*v{i} + (1-beta2)*(g.^2);
    mhat = m{i} / (1 - beta1^t);
    vhat = v{i} / (1 - beta2^t);
    W = L.Value{i};
    if contains(L.Parameter(i),'Weights')
        W = W - lr * weightDecay * W;   % decoupled decay
    end
    W = W - lr * mhat ./ (sqrt(vhat) + eps);
    L.Value{i} = W;
end
net.Learnables = L;
end

function lr = i_cosineLR(baseLR, t, T)
lr = 0.5*baseLR*(1 + cos(pi * t / max(T,1)));
end

function [acc, macroF1] = i_evaluate_cls(net, dsVal, numClasses, toDevice)
allY = []; allP = [];
dsVal.reset();
while dsVal.hasdata()
    [Xb, Yb, ~] = dsVal.next();
    dlX = dlarray(single(Xb'), 'CB'); dlX = toDevice(dlX);
    logits = forward(net, dlX, 'Outputs','fc_logits');
    P = softmax(logits); P = gather(extractdata(P))';
    allP = [allP; P]; %#ok<AGROW>
    allY = [allY; double(Yb)]; %#ok<AGROW>
end
[acc, macroF1] = i_cls_metrics(allY, allP, numClasses);
end

function [acc, macroF1, microF1, yTrue, yPred, yProb] = i_final_eval(net, dsVal, numClasses, toDevice)
yTrue = []; yProb = [];
dsVal.reset();
while dsVal.hasdata()
    [Xb, Yb, ~] = dsVal.next();
    dlX = dlarray(single(Xb'), 'CB'); dlX = toDevice(dlX);
    logits = forward(net, dlX, 'Outputs','fc_logits');
    P = softmax(logits); P = gather(extractdata(P))';
    yProb = [yProb; P]; %#ok<AGROW>
    yTrue = [yTrue; double(Yb)]; %#ok<AGROW>
end
[acc, macroF1, microF1, yPred] = i_cls_metrics_full(yTrue, yProb, numClasses);
end

function [acc, macroF1] = i_cls_metrics(yTrue, yProb, C)
[~, yPred] = max(yProb,[],2);
acc = mean(yPred == yTrue);
F1s = zeros(C,1);
for c=1:C
    tp = sum((yPred==c) & (yTrue==c));
    fp = sum((yPred==c) & (yTrue~=c));
    fn = sum((yPred~=c) & (yTrue==c));
    prec = tp / max(tp+fp,1);
    rec  = tp / max(tp+fn,1);
    F1s(c) = 2*prec*rec / max(prec+rec, eps);
end
macroF1 = mean(F1s);
end

function [acc, macroF1, microF1, yPred] = i_cls_metrics_full(yTrue, yProb, C)
[acc, macroF1] = i_cls_metrics(yTrue, yProb, C);
[~, yPred] = max(yProb,[],2);
tp=0; fp=0; fn=0;
for c=1:C
    tp = tp + sum((yPred==c) & (yTrue==c));
    fp = fp + sum((yPred==c) & (yTrue~=c));
    fn = fn + sum((yPred~=c) & (yTrue==c));
end
prec = tp / max(tp+fp,1);
rec  = tp / max(tp+fn,1);
microF1 = 2*prec*rec / max(prec+rec, eps);
end

function y = i_toDevice(x, useGPU)
if useGPU
    y = gpuArray(x);
else
    y = x;
end
end