clc; clear; close all;
load('SourceDomain.mat')
% fs = 12000; % 采样频率 (Hz)
[FeatureTable, FeatureNames] = extract_bearing_features_fs12000(SourceDomain);
SourceDomain_Feature = FeatureTable;
save('SourceDomain_Feature.mat','SourceDomain_Feature')

% 机理驱动的轴承特征提取
function [FeatureTable, FeatureNames] = extract_bearing_features_fs12000(SourceDomain, varargin)
% 输入:
%   SourceDomain: table，列包含
%     FaultSize, RPM, LoadHorsepower, acc_time, WorkStatus,
%     NumberofRollingElement, elementdiameter(inch), Diameter(inch)


% 参数:
%   'ContactAngleDeg' : 接触角(度)，默认0
%   'MaxHarmonic'     : 谐波个数，默认5
%   'Sidebands'       : 每侧边带数量，默认3
%   'BandFrac'        : 包络分析高频共振带[0.10 0.45]（相对Nyquist）
%   'WindowHz'        : 特征频率聚合半窗(Hz)，默认10
%   'UseZscore'       : 是否对数值特征做zscore，默认false
%   'Fs'              : 采样频率，默认12000
p = inputParser;
p.addParameter('ContactAngleDeg', 0);
p.addParameter('MaxHarmonic', 5);
p.addParameter('Sidebands', 3);
p.addParameter('BandFrac', [0.10 0.45]);
p.addParameter('WindowHz', 10);
p.addParameter('UseZscore', false);
p.addParameter('Fs', 12000);
p.parse(varargin{:});
opt = p.Results;

assert(istable(SourceDomain), 'SourceDomain 必须是 table');
reqVars = ["FaultSize","RPM","LoadHorsepower","acc_time","WorkStatus", ...
           "NumberofRollingElement","elementdiameter","Diameter"];
missing = setdiff(reqVars, string(SourceDomain.Properties.VariableNames));
assert(isempty(missing), 'SourceDomain 缺少列: %s', strjoin(missing, ', '));

Fs = opt.Fs;             % 统一采样频率（12000 Hz）
N = height(SourceDomain);

% ================== 特征名定义 ==================
TimeFeatNames = { ...
    'td_mean','td_rms','td_std','td_var','td_skew','td_kurt', ...
    'td_pp','td_crestfactor','td_impulsefactor','td_shapefactor', ...
    'td_clearancefactor','td_marginfactor', ...
    'td_absmean','td_median','td_iqr', ...
    'td_envelope_kurtosis','td_teager_energy_mean'};

FreqFeatNames = { ...
    'sp_spectral_centroid','sp_spectral_entropy','sp_spectral_kurtosis', ...
    'sp_band_energy_low','sp_band_energy_mid','sp_band_energy_high'};

EnvMechFeatNames = generate_mech_feature_names(opt.MaxHarmonic, opt.Sidebands);
ACFeatNames = {'ac_consistency_bpfo','ac_consistency_bpfi','ac_consistency_bsf','ac_consistency_ftf'};
NonInputNames = {'FaultSize','WorkStatus','RPM','LoadHorsepower'};

FeatureCell = cell(N,1);

% ================== 主循环：逐样本 ==================
phi = deg2rad(opt.ContactAngleDeg);
for i = 1:N
    % -------- 信号 --------
    x = extract_signal(SourceDomain.acc_time{i});  % 支持向量/timetable/结构体/嵌套cell
    x = x(:);
    if isempty(x), x = 0; end
    x = x - mean(x);

    % -------- 工况/几何 --------
    fr = SourceDomain.RPM(i) / 60;                   % 转频 Hz
    n  = SourceDomain.NumberofRollingElement(i);
    d  = SourceDomain.elementdiameter(i);            % inch
    D  = SourceDomain.Diameter(i);                   % inch

    % 特征频率
    bpfo = (n*fr/2) * (1 - (d/D)*cos(phi));
    bpfi = (n*fr/2) * (1 + (d/D)*cos(phi));
    bsf  = (D/(2*d)) * (1 - ((d/D)*cos(phi))^2) * fr;
    ftf  = (fr/2)    * (1 - (d/D)*cos(phi));

    % -------- 时域特征 --------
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

    % -------- 频域与包络谱 --------
    [sc, sent, skut, Eband] = spectral_summary(x, Fs);
    freq_feats = [sc, sent, skut, Eband];

    % 高频带通 -> 包络 -> 包络谱（冲击调制机理）
    try
        [envF, envA] = envelope_spectrum(x, Fs, opt.BandFrac);
    catch
        % 回退：直通包络
        env = abs(hilbert(x));
        [envA, envF] = onesided_spectrum(env, Fs);
    end

    mech_feats = mech_env_features(envF, envA, fr, [bpfo,bpfi,bsf,ftf], ...
                                   opt.MaxHarmonic, opt.Sidebands, opt.WindowHz);

    ac_feats   = ac_consistency(x, Fs, [bpfo,bpfi,bsf,ftf]);

    FeatureCell{i} = [time_feats, freq_feats, mech_feats, ac_feats];
end

% ================== 汇总与返回 ==================
AllFeat = cell2mat(FeatureCell);
FeatureNames = [TimeFeatNames, FreqFeatNames, EnvMechFeatNames, ACFeatNames];

if opt.UseZscore
    mu = mean(AllFeat,1,'omitnan'); 
    sg = std(AllFeat,0,1,'omitnan'); 
    sg(sg==0) = 1;
    AllFeat = (AllFeat - mu) ./ sg;
end

FeatureTable = array2table(AllFeat, 'VariableNames', FeatureNames);
FeatureTable = [FeatureTable, SourceDomain(:, NonInputNames)];

end % ===== 主函数结束 =====


% ================== 辅助函数 ==================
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

function names = generate_mech_feature_names(K, S)
base = {'BPFO','BPFI','BSF','FTF'};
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

function feats = mech_env_features(f, A, fr, fdefs, K, S, winHz)
if isempty(f), feats = nan(1, 2*numel(fdefs) + S*numel(fdefs) + numel(fdefs)); return; end
totalE = sum(A.^2) + eps;
feats = [];
for j = 1:numel(fdefs)
    fd = fdefs(j);
    % 谐波聚合 + 归一化最大峰值
    harmE = 0; peakNorm = 0;
    for k = 1:K
        fk = k*fd;
        idx = abs(f - fk) <= winHz;
        if any(idx)
            harmE = harmE + sum(A(idx).^2);
            peakNorm = max(peakNorm, max(A(idx))/max(sqrt(totalE), eps));
        end
    end
    feats = [feats, harmE/totalE, peakNorm];
    % 边带聚合
    for m = 1:S
        sbE = 0;
        for k = 1:K
            fkL = k*fd - m*fr; fkR = k*fd + m*fr;
            idxL = abs(f - fkL) <= winHz;
            idxR = abs(f - fkR) <= winHz;
            sbE = sbE + sum(A(idxL).^2) + sum(A(idxR).^2);
        end
        feats = [feats, sbE/totalE];
    end
    % SNR-like
    mainIdx = abs(f - fd) <= winHz;
    neighIdx= (f > max(fd-4*winHz,0) & f < fd-2*winHz) | (f > fd+2*winHz & f < fd+4*winHz);
    snr_like = (sum(A(mainIdx).^2)+eps) / (sum(A(neighIdx).^2)+eps);
    feats = [feats, snr_like];
end
end

function acf_feats = ac_consistency(x, fs, fdefs)
x = x(:) - mean(x);
if numel(x) < 10, acf_feats = nan(1,numel(fdefs)); return; end
Lmax = min(numel(x)-1, round(2*fs/min(fdefs(fdefs>0))));
if isempty(Lmax) || Lmax<3, acf_feats = nan(1,numel(fdefs)); return; end
ac = xcorr(x, Lmax, 'coeff');
mid = Lmax + 1;
acf_feats = zeros(1, numel(fdefs));
for j = 1:numel(fdefs)
    fd = fdefs(j);
    if fd<=0 || ~isfinite(fd), acf_feats(j) = NaN; continue; end
    tau = round(fs / fd);
    win = 3;
    idx = (mid+tau-win):(mid+tau+win);
    idx = idx(idx>=1 & idx<=numel(ac));
    acf_feats(j) = max(ac(idx));
end
end