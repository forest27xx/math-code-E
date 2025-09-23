clc; clear; close all;
load('SourceDomain.mat');  % 需要至少包含列：acc_time、RPM、WorkStatus

% === 提取特征===
[FeatureTable, FeatureNames] = extract_bearing_features_fs12000_noGeom(SourceDomain);

% 命名并保存
SourceDomain_Feature = FeatureTable;
save('SourceDomain_Feature.mat','SourceDomain_Feature');

% ======================== 函数区 ========================
function [FeatureTable, FeatureNames] = extract_bearing_features_fs12000_noGeom(SourceDomain, varargin)
% 输入:
%   SourceDomain: table，至少包含
%     RPM（若缺失会自适应估计）、acc_time、WorkStatus
%
% 参数:
%   'MaxHarmonic' : 轴频谐波个数（包络谱上聚合），默认5
%   'Sidebands'   : 每侧边带数量（以 fr 为步长），默认3
%   'BandFrac'    : 包络分析高频共振带 [0.10 0.45]（相对 Nyquist），默认[0.10 0.45]
%   'WindowHz'    : 特征频率聚合半窗(Hz)，默认10
%   'UseZscore'   : 是否对数值特征做 zscore，默认 false
%   'Fs'          : 采样频率，默认 12000
%   'FrMaxHz'     : 若需估计 fr，低频搜索上限(Hz)，默认 200
p = inputParser;
p.addParameter('MaxHarmonic', 5);
p.addParameter('Sidebands', 3);
p.addParameter('BandFrac', [0.10 0.45]);
p.addParameter('WindowHz', 10);
p.addParameter('UseZscore', false);
p.addParameter('Fs', 12000);
p.addParameter('FrMaxHz', 200);
p.parse(varargin{:});
opt = p.Results;

assert(istable(SourceDomain), 'SourceDomain 必须是 table');
reqMin = ["acc_time","WorkStatus"]; % 最小需求
missingMin = setdiff(reqMin, string(SourceDomain.Properties.VariableNames));
assert(isempty(missingMin), 'SourceDomain 缺少列: %s', strjoin(missingMin, ', '));

Fs = opt.Fs;
N  = height(SourceDomain);

% ---------- 特征名 ----------
TimeFeatNames = { ...
    'td_mean','td_rms','td_std','td_var','td_skew','td_kurt', ...
    'td_pp','td_crestfactor','td_impulsefactor','td_shapefactor', ...
    'td_clearancefactor','td_marginfactor', ...
    'td_absmean','td_median','td_iqr', ...
    'td_envelope_kurtosis','td_teager_energy_mean'};

FreqFeatNames = { ...
    'sp_spectral_centroid','sp_spectral_entropy','sp_spectral_kurtosis', ...
    'sp_band_energy_low','sp_band_energy_mid','sp_band_energy_high'};

% 仅依赖 fr 的“机理”替代特征（轴频谐波与边带）
ShaftFeatNames = generate_shaft_feature_names(opt.MaxHarmonic, opt.Sidebands);

% 仅依赖 fr 的自相关一致性
ACFeatNames = {'ac_consistency_fr'};

NonInputNames = {};  % 不再附加 FaultSize/LoadHorsepower/几何列
% 如需保留 RPM 与 WorkStatus 供后续建模使用，可在末尾拼接（见下文）

FeatureCell = cell(N,1);
fr_used     = zeros(N,1);   % 记录每个样本最终使用的 fr（Hz）

% ---------- 主循环 ----------
for i = 1:N
    % 取信号
    x = extract_signal(SourceDomain.acc_time{i});
    x = x(:);
    if isempty(x), x = 0; end
    x = x - mean(x);

    % 取 RPM（若不存在或无效，则估计 fr）
    fr = NaN;
    hasRPM = ismember('RPM', SourceDomain.Properties.VariableNames);
    if hasRPM
        fr = double(SourceDomain.RPM(i))/60;
        if ~isfinite(fr) || fr<=0, fr = NaN; end
    end
    if isnan(fr)
        fr = estimate_shaft_freq(x, Fs, opt.FrMaxHz);  % 兜底估计
    end
    fr_used(i) = fr;

    % ==== 时域特征 ====
    xa = abs(x); epsv = 1e-12;
    td_mean  = mean(x);
    td_rms   = rms(x);
    td_std   = std(x);
    td_var   = var(x);
    td_skew  = skewness(x);
    td_kurt  = kurtosis(x);
    td_pp    = max(x) - min(x);
    td_crest = max(abs(x)) / max(td_rms, epsv);
    td_imp   = max(abs(x)) / max(mean(xa), epsv);
    td_shape = td_rms / max(mean(xa), epsv);
    td_clear = max(xa) / max((mean(sqrt(xa))^2), epsv);
    td_margin= max(xa) / max((mean(xa)^2), epsv);
    td_absm  = mean(xa);
    td_med   = median(x);
    td_iqr   = iqr(x);
    env_kurt = envelope_kurtosis(x);
    teager_m = mean(teager_energy(x));
    time_feats = [td_mean,td_rms,td_std,td_var,td_skew,td_kurt, ...
                  td_pp,td_crest,td_imp,td_shape,td_clear,td_margin, ...
                  td_absm,td_med,td_iqr,env_kurt,teager_m];

    % ==== 频域统计 ====
    [sc, sent, skut, Eband] = spectral_summary(x, Fs);
    freq_feats = [sc, sent, skut, Eband];

    % ==== 包络谱 & 轴频谐波/边带特征（仅依赖 fr）====
    try
        [envF, envA] = envelope_spectrum(x, Fs, opt.BandFrac);
    catch
        env = abs(hilbert(x));
        [envA, envF] = onesided_spectrum(env, Fs);
    end
    shaft_feats = shaft_env_features(envF, envA, fr, opt.MaxHarmonic, opt.Sidebands, opt.WindowHz);

    % ==== 自相关一致性（轴周期）====
    ac_feats = ac_consistency_fr(x, Fs, fr);

    FeatureCell{i} = [time_feats, freq_feats, shaft_feats, ac_feats];
end

AllFeat = cell2mat(FeatureCell);
FeatureNames = [TimeFeatNames, FreqFeatNames, ShaftFeatNames, ACFeatNames];

% 可选：z-score（对数值特征）
if opt.UseZscore
    mu = mean(AllFeat,1,'omitnan'); 
    sg = std(AllFeat,0,1,'omitnan'); 
    sg(sg==0) = 1;
    AllFeat = (AllFeat - mu) ./ sg;
end

% 输出表：特征 + 标签/工况（必要时保留 RPM 与 WorkStatus）
FeatureTable = array2table(AllFeat, 'VariableNames', FeatureNames);

% 附加 WorkStatus（若存在）
if ismember('WorkStatus', SourceDomain.Properties.VariableNames)
    FeatureTable.WorkStatus = SourceDomain.WorkStatus;
end
% 附加 RPM（若存在原始 RPM，也可加上；否则用 fr_used*60 返回“估计RPM”）
if ismember('RPM', SourceDomain.Properties.VariableNames)
    FeatureTable.RPM = SourceDomain.RPM;
else
    FeatureTable.EstimatedRPM = round(fr_used*60);
end

end % ===== 函数结束 =====

% ================== 工具函数们 ==================
function x = extract_signal(val)
% 鲁棒取出一段加速度向量
if isnumeric(val)
    x = val(:);
    return;
elseif isa(val,'timetable')
    x = val{:,1};
    return;
elseif isstruct(val)
    if isfield(val,'Data'); x = val.Data(:); return; end
    if isfield(val,'x');    x = val.x(:);    return; end
end
if iscell(val) && ~isempty(val)
    x = extract_signal(val{1});
    return;
end
x = double.empty(0,1);
end

function val = envelope_kurtosis(x)
x = x(:) - mean(x);
env = abs(hilbert(x));
if isempty(env) || all(env==0), val = 0; else, val = kurtosis(env); end
end

function te = teager_energy(x)
x = x(:);
if numel(x) < 3, te = zeros(size(x)); return; end
tk = x(2:end-1).^2 - x(1:end-2).*x(3:end);
te = [0; tk; 0];
end

function [sc, sent, skut, Eband] = spectral_summary(x, fs)
[Xmag, f] = onesided_spectrum(x - mean(x), fs);
ps = Xmag.^2; psum = sum(ps) + eps;
sc   = sum(f(:).*ps(:))/psum;
p    = ps / psum; p(p<=0) = eps;
sent = -sum(p .* log(p));
skut = kurtosis(Xmag);
fn   = f / (fs/2);
E_low = sum(ps(fn<=0.2)) / psum;
E_mid = sum(ps(fn>0.2 & fn<=0.6)) / psum;
E_high= sum(ps(fn>0.6)) / psum;
Eband = [E_low, E_mid, E_high];
end

function [envF, envA] = envelope_spectrum(x, fs, bandFrac)
x = x(:) - mean(x);
fl = max(1, bandFrac(1) * (fs/2));
fh = max(fl+1, bandFrac(2) * (fs/2));
[b,a] = butter(4, [fl, fh]/(fs/2), 'bandpass');
xb = filtfilt(b,a,x);
env = abs(hilbert(xb));
[envA, envF] = onesided_spectrum(env, fs);
end

function [A, f] = onesided_spectrum(x, fs)
N = numel(x);
if N==0, A=[]; f=[]; return; end
w = hann(N);
X = fft(x(:).*w);
A = abs(X(1:floor(N/2)+1));
A(2:end-1) = 2*A(2:end-1);
f = (0:floor(N/2))' * (fs/N);
end

function names = generate_shaft_feature_names(K, S)
% 仅依赖 fr 的包络谱机理替代：谐波能量/峰值 + 轴频侧带能量 + SNR-like
base = {'FR'};  % FR = shaft frequency
names = {};
for b = 1:numel(base)
    bb = base{b};
    names{end+1} = sprintf('env_%s_harm_energy_sum', bb);
    names{end+1} = sprintf('env_%s_harm_maxpeak_norm', bb);
    for s = 1:S
        names{end+1} = sprintf('env_%s_sideband%02d_energy_sum', bb, s);
    end
    names{end+1} = sprintf('env_%s_snr_like', bb);
end
end

function feats = shaft_env_features(f, A, fr, K, S, winHz)
% 基于包络谱，仅围绕 fr 的谐波/侧带聚合（替代 BPFO/BPFI/BSF/FTF）
if isempty(f) || ~isfinite(fr) || fr<=0
    feats = nan(1, 2 + S + 1); % harmEnergySum, harmMaxPeak, sidebands S 次, snr_like
    return;
end
totalE = sum(A.^2) + eps;
harmE = 0; peakNorm = 0;

% 谐波聚合 + 峰值归一化
for k = 1:K
    fk = k*fr;
    idx = abs(f - fk) <= winHz;
    if any(idx)
        harmE   = harmE + sum(A(idx).^2);
        peakNorm= max(peakNorm, max(A(idx))/max(sqrt(totalE), eps));
    end
end

% 侧带能量（以 fr 为间隔）
sbEs = zeros(1,S);
for m = 1:S
    sbE = 0;
    for k = 1:K
        fkL = k*fr - m*fr; fkR = k*fr + m*fr;
        idxL = abs(f - fkL) <= winHz;
        idxR = abs(f - fkR) <= winHz;
        sbE = sbE + sum(A(idxL).^2) + sum(A(idxR).^2);
    end
    sbEs(m) = sbE/totalE;
end

% SNR-like：主轴频附近 vs 邻域
mainIdx = false(size(f));
for k = 1:K
    mainIdx = mainIdx | (abs(f - k*fr) <= winHz);
end
neighIdx= (f > max(fr-4*winHz,0) & f < fr-2*winHz) | (f > fr+2*winHz & f < fr+4*winHz);
snr_like = (sum(A(mainIdx).^2)+eps) / (sum(A(neighIdx).^2)+eps);

feats = [harmE/totalE, peakNorm, sbEs, snr_like];
end

function acf_val = ac_consistency_fr(x, fs, fr)
% 在自相关上检验“轴周期”一致性
x = x(:) - mean(x);
if ~isfinite(fr) || fr<=0 || numel(x) < 10
    acf_val = NaN; return;
end
tau = round(fs / fr);
Lmax = min(numel(x)-1, 2*tau+10);
if Lmax < 3, acf_val = NaN; return; end
ac = xcorr(x, Lmax, 'coeff');
mid = Lmax + 1;
win = 3; idx = (mid+tau-win):(mid+tau+win);
idx = idx(idx>=1 & idx<=numel(ac));
acf_val = max(ac(idx));
end

function fr = estimate_shaft_freq(x, fs, frMaxHz)
% 低频段（0~frMaxHz）谱峰位置
x = x(:) - mean(x);
[A, f] = onesided_spectrum(x, fs);
if isempty(A), fr = NaN; return; end
mask = (f >= 1) & (f <= frMaxHz);
[~,ix] = max(A(mask));
ff = f(mask);
if isempty(ix), fr = NaN; else, fr = ff(ix); end
end
