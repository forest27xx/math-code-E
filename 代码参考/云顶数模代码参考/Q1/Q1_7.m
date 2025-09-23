clc; clear; close all;
load('proedDE.mat')
load("proedFE.mat")
load("proedNormal.mat")

% 提取信息：故障尺寸、RPM、LoadHorsepower（迁移时不考虑）、滚动体数、滚动体直径、轴承节径、acc_time、故障类型或无故障
% DE的三种故障
SourceDomain = proedDE(:,{'FaultSize','RPM','LoadHorsepower','acc_time','WorkStatus'});
SourceDomain.FaultSize = str2double(SourceDomain.FaultSize)./1000; %转成数字格式
SourceDomain.NumberofRollingElement = 9*ones(size(SourceDomain,1),1);
SourceDomain.elementdiameter = 0.3126*ones(size(SourceDomain,1),1);
SourceDomain.Diameter = 1.537*ones(size(SourceDomain,1),1);
% FE的三种故障
FproedFE = proedFE(:,{'FaultSize','RPM','LoadHorsepower','acc_time','WorkStatus'});
FproedFE.FaultSize = str2double(FproedFE.FaultSize)./1000;
FproedFE.NumberofRollingElement = 9*ones(size(FproedFE,1),1);
FproedFE.elementdiameter = 0.2656*ones(size(FproedFE,1),1);
FproedFE.Diameter = 1.122*ones(size(FproedFE,1),1);
SourceDomain = [SourceDomain;FproedFE];
% 纳入无故障样本
%先是DE侧
DENormal = proedNormal(:,{'FaultSize','RPM','LoadHorsepower','DE_time','WorkStatus'});
DENormal.FaultSize = str2double(DENormal.FaultSize)./1000;
DENormal.NumberofRollingElement = 9*ones(size(DENormal,1),1);
DENormal.elementdiameter = 0.3126*ones(size(DENormal,1),1);
DENormal.FaultSize = zeros(size(DENormal,1),1);
DENormal.Diameter = 1.537*ones(size(DENormal,1),1);
DENormal = renamevars(DENormal, {'DE_time'},{'acc_time'});
SourceDomain = [SourceDomain;DENormal];
%再是FE侧
FENormal = proedNormal(:,{'FaultSize','RPM','LoadHorsepower','FE_time','WorkStatus'});
FENormal.FaultSize = str2double(FENormal.FaultSize)./1000;
FENormal.NumberofRollingElement = 9*ones(size(FENormal,1),1);
FENormal.elementdiameter = 0.2656*ones(size(FENormal,1),1);
FENormal.Diameter = 1.122*ones(size(FENormal,1),1);
FENormal.FaultSize = zeros(size(FENormal,1),1);
FENormal = renamevars(FENormal, {'FE_time'},{'acc_time'});
SourceDomain = [SourceDomain;FENormal];
save('SourceDomain.mat','SourceDomain')
