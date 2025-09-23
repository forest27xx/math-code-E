clc; clear; close all;

R = train_pinn_source_domain('TestRatio',0.2,'MiniBatchSize',512, ...
    'MaxEpochs',60,'LR',3e-3,'LambdaPhys',0.4,'AlphaReg',0.25);

function R = train_pinn_source_domain(varargin)
% PINN for Source-Domain Fault Diagnosis on tabular features
% 读取 SourceDomain_Feature.mat（必须包含 WorkStatus / FaultSize / RPM 及若干数值特征）
% 训练：分类(WorkStatus) + 尺寸回归(FaultSize) + 物理残差(机理一致性)
% 评估：混淆矩阵、ROC、指标打印；导出模型与评估结果

%% ----------------- 超参数 -----------------
p = inputParser;
p.addParameter('MatFile','SourceDomain_Feature.mat',@(s)ischar(s)||isstring(s));
p.addParameter('TestRatio',0.2,@(x)x>0&&x<1);
p.addParameter('MiniBatchSize',512,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('MaxEpochs',60,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('LR',3e-3,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('WeightDecay',1e-4,@(x)isnumeric(x)&&isscalar(x)&&x>=0);
p.addParameter('LabelSmoothing',0.05,@(x)isnumeric(x)&&x>=0&&x<0.5);
p.addParameter('AlphaReg',0.25,@(x)isnumeric(x)&&isscalar(x)&&x>=0);   % 尺寸回归权重
p.addParameter('LambdaPhys',0.4,@(x)isnumeric(x)&&isscalar(x)&&x>=0);  % 物理残差权重
p.addParameter('EarlyStopPatience',8,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.addParameter('Seed',42,@(x)isnumeric(x));
p.addParameter('MaxTrainSeconds',900,@(x)isnumeric(x)&&isscalar(x)&&x>0);
p.parse(varargin{:});
opt = p.Results;

rng(opt.Seed,'twister');

%% ----------------- 加载与清洗 -----------------
S = load(opt.MatFile);
assert(isfield(S,'SourceDomain_Feature'),'mat 内应包含表格 SourceDomain_Feature');
T = S.SourceDomain_Feature;
assert(istable(T),'SourceDomain_Feature 必须是 table');

% 清除 RowNames 避免拼接问题
if ~isempty(T.Properties.RowNames)
    T.Properties.RowNames = {};
end

% 规范列命：必须含 WorkStatus / FaultSize / RPM
must = {'WorkStatus','FaultSize','RPM'};
for i=1:numel(must)
    assert(ismember(must{i}, T.Properties.VariableNames), ...
        '缺少必要列：%s', must{i});
end

% 输入列：去掉明显的标签/非特征列
dropNames = {'WorkStatus','FaultSize'};
inputVars = setdiff(T.Properties.VariableNames, dropNames,'stable');

% 仅保留数值（其余做编码）
Xt = T(:,inputVars);
k=1;
while k<=width(Xt)
    v = Xt{:,k};
    if isnumeric(v)
        k=k+1; continue;
    end
    if iscellstr(v) || isstring(v) || iscategorical(v)
        Xt.(k) = double(categorical(v));
        k=k+1;
    else
        warning('列 %s 非数值，已删除。', Xt.Properties.VariableNames{k});
        Xt(:,k) = [];
    end
end

X = table2array(Xt);
Y = T.WorkStatus;  if ~iscategorical(Y), Y = categorical(Y); end
Siz = T.FaultSize; Siz(isnan(Siz)) = 0;
RPM = double(T.RPM); FR = RPM/60;  % 转频

classNames = categories(Y);
C = numel(classNames);

% ------- 物理指示特征列索引（大小写鲁棒） -------
colIdx = @(name) find(strcmpi(Xt.Properties.VariableNames, name), 1);
ix_envRMS = colIdx('envRMS');  if isempty(ix_envRMS), ix_envRMS = colIdx('envrms'); end
ix_envP2P = colIdx('envP2P');  if isempty(ix_envP2P), ix_envP2P = colIdx('envp2p'); end
ix_kurt   = colIdx('kurt');    if isempty(ix_kurt),   ix_kurt   = colIdx('kurtosis'); end
ix_rms    = colIdx('rms');

% 回退策略：若 envRMS/envP2P 缺失，用 rms 代替
if isempty(ix_envRMS) && ~isempty(ix_rms), ix_envRMS = ix_rms; end
if isempty(ix_envP2P) && ~isempty(ix_rms), ix_envP2P = ix_rms; end

% ---- 兜底：确保三者都有索引（没有就补一列常数0占位）----
if isempty(ix_envRMS)
    X = [X zeros(size(X,1),1)];
    ix_envRMS = size(X,2);
    Xt.envRMS_fallback = X(:,ix_envRMS);  %#ok<STRNU>
end
if isempty(ix_envP2P)
    X = [X zeros(size(X,1),1)];
    ix_envP2P = size(X,2);
    Xt.envP2P_fallback = X(:,ix_envP2P);  %#ok<STRNU>
end
if isempty(ix_kurt)
    X = [X zeros(size(X,1),1)];
    ix_kurt = size(X,2);
    Xt.kurt_fallback = X(:,ix_kurt);      %#ok<STRNU>
end

% 分层划分
cv = cvpartition(Y,'Holdout',opt.TestRatio);
tr = training(cv); te = test(cv);

Xtr = X(tr,:);  Xte = X(te,:);
Ytr = Y(tr);    Yte = Y(te);
Str = Siz(tr);  Ste = Siz(te);
FRtr = FR(tr);  FRte = FR(te);

% 仅用训练集统计量做标准化
mu = mean(Xtr,1,'omitnan'); sg = std(Xtr,0,1,'omitnan'); sg(sg==0)=1;
Xtr = (Xtr - mu) ./ sg; 
Xte = (Xte - mu) ./ sg;

% 类权重（样本均衡）
cnt = countcats(Ytr);
wCls = sum(cnt) ./ max(cnt,1);
wCls = wCls / mean(wCls);

%% ----------------- 构建 PINN 模型 -----------------
useGPU = canUseGPU;

numFeat = size(Xtr,2);
layersShared = [
    featureInputLayer(numFeat,'Name','in')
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
    fullyConnectedLayer(C,'Name','fc_logits')
    softmaxLayer('Name','softmax') % 训练时不用此层，便于导出结构
];

layersReg = [
    fullyConnectedLayer(16,'Name','fc_reg1','WeightsInitializer','he')
    reluLayer('Name','relu_reg1')
    fullyConnectedLayer(1,'Name','fc_size')
];

lgraph = layerGraph(layersShared);
lgraph = addLayers(lgraph, layersCls);
lgraph = addLayers(lgraph, layersReg);
lgraph = connectLayers(lgraph,'relu3','fc_cls1');
lgraph = connectLayers(lgraph,'relu3','fc_reg1');
net = dlnetwork(lgraph);

% ===== 物理残差参数（可学习的“机理映射系数”）=====
phys.alpha = dlarray(single([0.8, 0.2, 0.05]')); % [a1;a2;a3]
phys.bias  = dlarray(single(0.0));               % a0
phys.theta = dlarray(single(0.3));               % 正常类先验强度（logits 正则系数）

% 把物理参数也一起用 AdamW 更新
adam.state = struct();
adamPhys.state = struct();

%% ----------------- Mini-batches -----------------
mb = opt.MiniBatchSize;
dsTrain = i_minibatch(Xtr, Ytr, Str, FRtr, mb, true);
dsVal   = i_minibatch(Xte, Yte, Ste, FRte, mb, false);

%% ----------------- 训练循环 -----------------
bestF1 = -inf; bestNet = net; bestPhys = phys; pat = 0;
baseLR = opt.LR;
numIters = ceil(size(Xtr,1)/mb);
tAll = tic;

% 打印信息（兼容无 ?: 操作符）
gpuStr = '';
if useGPU
    gpuStr = ' (GPU)';
end
fprintf('==> Train PINN: epochs=%d, batch=%d, features=%d, classes=%d%s\n', ...
    opt.MaxEpochs, mb, numFeat, C, gpuStr);

hist = struct('loss',[],'valAcc',[],'valF1',[],'lr',[]);

% 确定“正常类”索引（更稳健从标签名中查找）
idxN = find(classNames=="Normal", 1);  % 如果你的正常类标签是 'Normal'，改成 =="Normal"
if isempty(idxN), idxN = 1; end

for ep = 1:opt.MaxEpochs
    it = 0; runLoss = 0;
    dsTrain.reset();
    lr = i_cosineLR(baseLR, ep-1, opt.MaxEpochs);
    hist.lr(end+1) = lr;

    h = waitbar(0,sprintf('Epoch %d/%d | LR=%.3g',ep,opt.MaxEpochs,lr));
    tB = tic; ema=[];

    while dsTrain.hasdata()
        it = it + 1;
        [Xb, Yb, Sb, FRb] = dsTrain.next();
        B = size(Xb,1);
        % one-hot with label smoothing
        I = eye(C,'single'); Yoh = I(double(grp2idx(Yb)), :)';
        if opt.LabelSmoothing>0
            Yoh = Yoh*(1 - opt.LabelSmoothing) + (opt.LabelSmoothing/C);
        end

        dlX = i_toDevice(dlarray(single(Xb'),'CB'), useGPU);
        dlY = i_toDevice(dlarray(single(Yoh)), useGPU);
        dlS = i_toDevice(dlarray(single(Sb')), useGPU);

        % -------- 批内取物理指示特征，保证是 3×B --------
        env_rms = single(Xb(:, ix_envRMS))';
        env_p2p = single(Xb(:, ix_envP2P))';
        kurt_v  = single(Xb(:, ix_kurt))';
        dlEnv = i_toDevice(dlarray([env_rms; env_p2p; kurt_v], 'CB'), useGPU);  % 3×B
        dlFR  = i_toDevice(dlarray(single(FRb'),'CB'), useGPU); %#ok<NASGU>

        % 前向 + 梯度
        [loss, gradsNet, gradsPhys] = dlfeval(@i_pinn_grad, net, dlX, dlY, dlS, ...
            dlEnv, phys, single(wCls(:)), opt, idxN);

        % 记录与回传
        runLoss = runLoss + double(gather(extractdata(loss)));

        % 更新网络
        [net, adam.state]      = i_adamw_update(net, gradsNet, lr, opt.WeightDecay, adam.state);
        % 更新物理参数
        [phys, adamPhys.state] = i_adamw_update_phys(phys, gradsPhys, lr, 1e-4, adamPhys.state);

        % 进度条
        dt=toc(tB); tB=tic; ema = i_ema(ema,dt);
        rem = ema*(numIters-it);
        waitbar(it/numIters, h, sprintf('Epoch %d/%d | %d/%d | ETA %.1fs | Loss %.4f', ...
            ep,opt.MaxEpochs,it,numIters,rem,runLoss/max(1,it)));

        if toc(tAll) > opt.MaxTrainSeconds
            if isvalid(h), close(h); end
            fprintf('==> 达到时限，停止。\n'); 
            break; 
        end
    end
    if isvalid(h), close(h); end
    if toc(tAll) > opt.MaxTrainSeconds, break; end

    % 验证
    [valAcc, valF1] = i_eval_val(net, dsVal, C, useGPU);
    hist.loss(end+1)   = runLoss/max(1,it);
    hist.valAcc(end+1) = valAcc;
    hist.valF1(end+1)  = valF1;
    fprintf('Epoch %3d/%3d | loss=%.4f | valAcc=%.2f%% | valF1=%.3f | lr=%.4g\n', ...
        ep, opt.MaxEpochs, hist.loss(end), 100*valAcc, valF1, lr);

    if valF1 > bestF1
        bestF1 = valF1; bestNet = net; bestPhys = phys; pat = 0;
    else
        pat = pat + 1;
        if pat >= opt.EarlyStopPatience
            fprintf('==> Early stopping at epoch %d (best F1=%.3f)\n', ep, bestF1);
            break;
        end
    end
end

net = bestNet; phys = bestPhys;

%% ----------------- 最终测试评估 -----------------
[acc, macroF1, microF1, yTrue, yPred, yProb] = i_eval_full(net, dsVal, C, useGPU);
set(groot,'defaultFigureColor','w');
figure('Color','w','Position',[80 80 680 560]);
cm = confusionchart(categorical(yTrue), categorical(yPred), ...
    'RowSummary','row-normalized','ColumnSummary','column-normalized', ...
    'Normalization','row-normalized');
cm.Title = sprintf('Confusion Matrix (Acc=%.2f%%, Macro-F1=%.3f)',100*acc,macroF1);

figure('Color','w','Position',[100 100 680 560]); hold on; box on;
AUCs = zeros(1,C); H = gobjects(1,C); co = lines(max(C,7)); colororder(gca,co);
for c=1:C
    yt = (yTrue==c);
    [Xr,Yr,~,AUC] = perfcurve(double(yt), yProb(:,c), 1);
    H(c) = plot(Xr,Yr,'LineWidth',2);
    AUCs(c) = AUC;
end
plot([0 1],[0 1],'k--','HandleVisibility','off'); axis square; grid on;
xlabel('FPR'); ylabel('TPR');
legend(arrayfun(@(i)sprintf('%s (AUC=%.3f)',string(classNames(i)),AUCs(i)),1:C,'uni',0),'Location','southeast');
title('One-vs-Rest ROC');

% 输出结果
R = struct();
R.Net = net; R.Phys = phys; R.ClassNames = classNames;
R.Metrics = struct('Acc',acc,'MacroF1',macroF1,'MicroF1',microF1,'AUC',AUCs);
R.Preprocess = struct('mu',mu,'sigma',sg,'inputVars',{Xt.Properties.VariableNames}, ...
                      'ix_envRMS',ix_envRMS,'ix_envP2P',ix_envP2P,'ix_kurt',ix_kurt);
R.Options = opt;
save('PINN_source_domain_model.mat','-struct','R');

fprintf('==> 测试 Acc=%.2f%% | Macro-F1=%.3f | 模型已保存：PINN_source_domain_model.mat\n',100*acc,macroF1);

end % ====== 主函数结束 ======

%% ======================= PINN 核心与工具函数 =======================
function [loss, gradsNet, gradsPhys] = i_pinn_grad(net, dlX, dlY, dlS, dlEnv, phys, wCls, opt, normalIdx)
% dlX:  features (CB)         dlY: one-hot (CB)
% dlS:  true size (CB, 1×B)   dlEnv: [envRMS; envP2P; kurt] (CB, 3×B)
% phys: learnable physics params: alpha(3×1), bias(1), theta(1)

% 若异常导致少于3行，进行零填充，避免索引越界
if size(dlEnv,1) < 3
    pad = dlarray(zeros(3 - size(dlEnv,1), size(dlEnv,2), 'like', dlEnv), 'CB');
    dlEnv = [dlEnv; pad];
end

% 前向
[logits, dlS_pred] = forward(net, dlX, 'Outputs', {'fc_logits','fc_size'}); % logits: C×B, dlS_pred: 1×B
P = softmax(logits); % C×B

% 1) 分类交叉熵（带类权重 + 标签平滑已在外部做）
cw = dlarray(wCls(:),'CB');                 % C×1
ce = mean( -sum((dlY .* log(max(P, eps))) .* cw, 1) );

% 2) 尺寸回归（Huber）
delta = 0.02;
diffS = dlS_pred - dlS; absd = abs(diffS);
huber = mean( (absd<=delta).*0.5.*(diffS.^2) + (absd>delta).*(delta.*absd - 0.5*delta^2) );

% 3) 物理残差（机理一致性）------------------------------------------
%    映射近似： a1*envRMS + a2*envP2P + a3*kurt + a0 ≈ S_pred
dlA = phys.alpha; dlB = phys.bias;
S_phys = sum(dlA .* dlEnv, 1) + dlB;      % 1×B
r_phys = S_phys - dlS_pred;               % 1×B
L_phys_map = mean(r_phys.^2);

%    正常类先验：低冲击度( envRMS/kurt 小 ) ⇒ 正常类对数几率更大
logitsN = logits(normalIdx,:);  % 1×B
imp = max(0, 0.5 - 0.5*normalize01(dlEnv(1,:)) - 0.5*normalize01(dlEnv(3,:)));
L_phys_logit = mean( ( -phys.theta .* imp .* logitsN ).^2 );

% 4) 权重衰减
L2 = i_l2norm(net);

% 5) 总损失
loss = ce + opt.AlphaReg*huber + opt.LambdaPhys*(L_phys_map + L_phys_logit) + opt.WeightDecay*L2;

% 求梯度
gradsNet  = dlgradient(loss, net.Learnables);
gradsPhys.alpha = dlgradient(loss, phys.alpha);
gradsPhys.bias  = dlgradient(loss, phys.bias);
gradsPhys.theta = dlgradient(loss, phys.theta);
end

function y = normalize01(x)
xmin = min(x,[],'all');
xmax = max(x,[],'all');
y = (x - xmin) ./ max(xmax - xmin, eps);
end

function [net, state] = i_adamw_update(net, grads, lr, wd, state)
% Robust AdamW for dlnetwork Learnables (table-based)
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;

L = net.Learnables;           % table: {Learnable, Parameter, Value}
n = size(L,1);

% --- 初始化或自修复 state 为 cell(n,1) ---
needInit = (~isfield(state,'m')) || (~iscell(state.m)) || (numel(state.m)~=n) || ...
           (~isfield(state,'v')) || (~iscell(state.v)) || (numel(state.v)~=n);
if needInit
    state.m = cell(n,1);
    state.v = cell(n,1);
    for i = 1:n
        state.m{i} = 0;
        state.v{i} = 0;
    end
end

for i = 1:n
    g = grads.Value{i};
    if isempty(g)
        % 某些参数没有梯度（如 BN 的非 learnable 统计量），跳过
        continue;
    end

    % 一致化类型（dlarray / gpuArray 都可与数值混算）
    mi = state.m{i}; vi = state.v{i};

    % 一阶/二阶动量
    mi = beta1*mi + (1-beta1)*g;
    vi = beta2*vi + (1-beta2)*(g.^2);
    mhat = mi ./ (1 - beta1);
    vhat = vi ./ (1 - beta2);

    % Decoupled weight decay（仅对 Weights）
    W = L.Value{i};
    paramName = string(L.Parameter(i));
    if contains(paramName, "Weights")
        W = W - lr * wd * W;
    end

    % Adam 步长
    W = W - lr * mhat ./ (sqrt(vhat) + eps);

    % 回写
    L.Value{i} = W;
    state.m{i} = mi;
    state.v{i} = vi;
end

net.Learnables = L;
end


function [phys, state] = i_adamw_update_phys(phys, grads, lr, wd, state)
% AdamW for physics parameters struct (alpha/bias/theta)
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;

Znames = {'alpha','bias','theta'};
if (~isfield(state,'m')) || (~iscell(state.m)) || (numel(state.m)~=numel(Znames)) || ...
   (~isfield(state,'v')) || (~iscell(state.v)) || (numel(state.v)~=numel(Znames))
    state.m = cell(numel(Znames),1);
    state.v = cell(numel(Znames),1);
    for j=1:numel(Znames)
        state.m{j} = 0;
        state.v{j} = 0;
    end
end

for j = 1:numel(Znames)
    name = Znames{j};
    if ~isfield(grads, name), continue; end
    g = grads.(name);
    if isempty(g), continue; end

    mj = state.m{j}; vj = state.v{j};

    mj = beta1*mj + (1-beta1)*g;
    vj = beta2*vj + (1-beta2)*(g.^2);
    mhat = mj ./ (1 - beta1);
    vhat = vj ./ (1 - beta2);

    W = phys.(name);
    W = W - lr * wd * W;
    W = W - lr * mhat ./ (sqrt(vhat) + eps);

    phys.(name) = W;
    state.m{j}  = mj;
    state.v{j}  = vj;
end
end

function [acc, macroF1] = i_eval_val(net, ds, C, useGPU)
yTrue = []; yProb = [];
ds.reset();
while ds.hasdata()
    [Xb, Yb, ~, ~] = ds.next();
    dlX = i_toDevice(dlarray(single(Xb'),'CB'), useGPU);
    logits = forward(net, dlX, 'Outputs','fc_logits');
    P = softmax(logits); P = gather(extractdata(P))';
    yProb = [yProb; P]; %#ok<AGROW>
    yTrue = [yTrue; double(grp2idx(Yb))]; %#ok<AGROW>
end
[acc, macroF1] = i_cls_metrics(yTrue, yProb, C);
end

function [acc, macroF1, microF1, yTrue, yPred, yProb] = i_eval_full(net, ds, C, useGPU)
yTrue = []; yProb = [];
ds.reset();
while ds.hasdata()
    [Xb, Yb, ~, ~] = ds.next();
    dlX = i_toDevice(dlarray(single(Xb'),'CB'), useGPU);
    logits = forward(net, dlX, 'Outputs','fc_logits');
    P = softmax(logits); P = gather(extractdata(P))';
    yProb = [yProb; P]; %#ok<AGROW>
    yTrue = [yTrue; double(grp2idx(Yb))]; %#ok<AGROW>
end
[acc, macroF1, microF1, yPred] = i_cls_metrics_full(yTrue, yProb, C);
end

function [acc, macroF1] = i_cls_metrics(yTrue, yProb, C)
[~, yPred] = max(yProb,[],2);
acc = mean(yPred == yTrue);
F1s = zeros(C,1);
for c=1:C
    tp = sum((yPred==c) & (yTrue==c));
    fp = sum((yPred==c) & (yTrue~=c));
    fn = sum((yPred~=c) & (yTrue==c));
    prec = tp / max(tp+fp,1); rec = tp / max(tp+fn,1);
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
prec = tp / max(tp+fp,1); rec = tp / max(tp+fn,1);
microF1 = 2*prec*rec / max(prec+rec, eps);
end

function ds = i_minibatch(X, Y, S, FR, bs, shuffle)
N = size(X,1);
idx = (1:N)'; if shuffle, idx = idx(randperm(N)); end
X = X(idx,:); Y = Y(idx); S = S(idx); FR = FR(idx);
numB = ceil(N/bs);
Batches = cell(numB,1);
for i=1:numB
    lo=(i-1)*bs+1; hi=min(i*bs,N);
    Batches{i} = { X(lo:hi,:), Y(lo:hi), S(lo:hi), FR(lo:hi) };
end
cur=0; nb=numel(Batches);
    function tf = hasdata(), tf = cur<nb; end
    function reset(), cur=0; end
    function [Xb,Yb,Sb,FRb] = next(), cur=cur+1; b=Batches{cur}; Xb=b{1}; Yb=b{2}; Sb=b{3}; FRb=b{4}; end
ds.hasdata=@hasdata; ds.reset=@reset; ds.next=@next;
end

function v = i_l2norm(net)
v = 0; L = net.Learnables;
for i=1:size(L,1)
    if contains(L.Parameter(i),'Weights')
        W = L.Value{i}; v = v + sum(W(:).^2);
    end
end
end

function y = i_toDevice(x, useGPU)
if useGPU
    y = gpuArray(x);
else
    y = x;
end
end

function lr = i_cosineLR(baseLR, t, T)
lr = 0.5*baseLR*(1 + cos(pi * t / max(T,1)));
end

function z = i_ema(z, x)
if isempty(z), z = x; else, z = 0.9*z + 0.1*x; end
end
