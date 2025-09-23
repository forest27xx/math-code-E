clc; clear; close all;

% 根目录路径
basePath = 'E:\Forest\Desktop\数学建模E题\代码参考\mat数据集\源域数据集\48kHz_DE_data';
formattedData = myFormat(basePath);
% 保存整理z后的数据
save('48kHz_DE_data.mat', 'formattedData', '-v7.3');


%% 下面是子函数
function formattedData = myFormat(basePath)
% 获取所有一级子文件夹（工作状态）
workStatusDirs = dir(basePath);
workStatusDirs = workStatusDirs([workStatusDirs.isdir]);
workStatusDirs = workStatusDirs(~ismember({workStatusDirs.name}, {'.','..'}));

% 初始化主表格
formattedData = table();
fileCount = 1;

% 定义元数据列
reservedCols = {'WorkStatus','MeasurementDirection','FaultSize','LoadHorsepower','RPM','FileName'};

% 收集所有变量名
allVarNames = containers.Map();
fprintf('扫描变量名...\n');
for i = 1:length(workStatusDirs)
    workStatusName = workStatusDirs(i).name;
    workStatusPath = fullfile(basePath, workStatusName);
    
    % 检查是否是OR文件夹（需要特殊处理）
    isORFolder = strcmpi(workStatusName, 'OR');
    
    if isORFolder
        % OR文件夹结构：工作状态 -> 测量方向 -> 故障尺寸 -> .mat文件
        measurementDirs = dir(workStatusPath);
        measurementDirs = measurementDirs([measurementDirs.isdir]);
        measurementDirs = measurementDirs(~ismember({measurementDirs.name},{'.','..'}));
        
        for j = 1:length(measurementDirs)
            measurementName = measurementDirs(j).name;
            measurementPath = fullfile(workStatusPath, measurementName);
            
            faultSizeDirs = dir(measurementPath);
            faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
            faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
            
            for k = 1:length(faultSizeDirs)
                faultSizePath = fullfile(measurementPath, faultSizeDirs(k).name);
                matFiles = dir(fullfile(faultSizePath, '*.mat'));
                
                for m = 1:length(matFiles)
                    filePath = fullfile(faultSizePath, matFiles(m).name);
                    try
                        varInfo = whos('-file', filePath);
                        for v = 1:length(varInfo)
                            varName = varInfo(v).name;
                            cleanVarName = regexprep(varName, '^X\d+_?', '');
                            if ~isempty(cleanVarName) && ...
                               ~ismember(cleanVarName, reservedCols) && ...
                               ~isKey(allVarNames, cleanVarName)
                                allVarNames(cleanVarName) = true;
                            end
                        end
                    catch ME
                        warning('文件扫描失败: %s\n错误信息:%s', filePath, ME.message);
                    end
                end
            end
        end
    else
        % 普通文件夹结构：工作状态 -> 故障尺寸 -> .mat文件
        faultSizeDirs = dir(workStatusPath);
        faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
        faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
        
        for j = 1:length(faultSizeDirs)
            faultSizePath = fullfile(workStatusPath, faultSizeDirs(j).name);
            matFiles = dir(fullfile(faultSizePath, '*.mat'));
            
            for k = 1:length(matFiles)
                filePath = fullfile(faultSizePath, matFiles(k).name);
                try
                    varInfo = whos('-file', filePath);
                    for v = 1:length(varInfo)
                        varName = varInfo(v).name;
                        cleanVarName = regexprep(varName, '^X\d+_?', '');
                        if ~isempty(cleanVarName) && ...
                           ~ismember(cleanVarName, reservedCols) && ...
                           ~isKey(allVarNames, cleanVarName)
                            allVarNames(cleanVarName) = true;
                        end
                    end
                catch ME
                    warning('文件扫描失败: %s\n错误信息:%s', filePath, ME.message);
                end
            end
        end
    end
end

cleanVarNames = keys(allVarNames);
dataVarNames  = setdiff(cleanVarNames, reservedCols, 'stable');
fprintf('发现 %d 个唯一数据列\n', length(dataVarNames));

% 第二遍：加载数据
fprintf('开始加载数据...\n');
for i = 1:length(workStatusDirs)
    workStatusName = workStatusDirs(i).name;
    workStatusPath = fullfile(basePath, workStatusName);
    
    % 检查是否是OR文件夹（需要特殊处理）
    isORFolder = strcmpi(workStatusName, 'OR');
    
    if isORFolder
        % OR文件夹结构：工作状态 -> 测量方向 -> 故障尺寸 -> .mat文件
        measurementDirs = dir(workStatusPath);
        measurementDirs = measurementDirs([measurementDirs.isdir]);
        measurementDirs = measurementDirs(~ismember({measurementDirs.name},{'.','..'}));
        
        for j = 1:length(measurementDirs)
            measurementName = measurementDirs(j).name;
            measurementPath = fullfile(workStatusPath, measurementName);
            
            faultSizeDirs = dir(measurementPath);
            faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
            faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
            
            for k = 1:length(faultSizeDirs)
                faultSizeName = faultSizeDirs(k).name;
                faultSizePath = fullfile(measurementPath, faultSizeName);
                matFiles = dir(fullfile(faultSizePath, '*.mat'));
                
                for m = 1:length(matFiles)
                    fileName = matFiles(m).name;
                    filePath = fullfile(faultSizePath, fileName);
                    
                    [loadHorsepower, rpmFromFile] = parseFileName(fileName);
                    
                    % 初始化行
                    currentRow = table();
                    currentRow.WorkStatus = {workStatusName};
                    currentRow.MeasurementDirection = {measurementName}; % 测量方向
                    currentRow.FaultSize = {faultSizeName};
                    currentRow.LoadHorsepower = loadHorsepower;
                    currentRow.RPM = rpmFromFile;
                    currentRow.FileName = {fileName};
                    
                    for v = 1:length(dataVarNames)
                        currentRow.(dataVarNames{v}) = {[]};
                    end
                    
                    try
                        matData = load(filePath);
                        varNames = fieldnames(matData);
                        
                        for v = 1:length(varNames)
                            varName = varNames{v};
                            cleanVarName = regexprep(varName, '^X\d+_?', '');
                            
                            if strcmpi(cleanVarName, 'RPM')
                                % 如果mat文件里有RPM变量 -> 合并
                                matRPM = matData.(varName);
                                if currentRow.RPM ~= 0
                                    fprintf('注意: RPM覆盖风险 (%s)\n', filePath);
                                end
                                currentRow.RPM = matRPM;
                            elseif ismember(cleanVarName, dataVarNames)
                                currentRow.(cleanVarName) = {matData.(varName)};
                            end
                        end
                        
                        if isempty(formattedData)
                            formattedData = currentRow;
                        else
                            formattedData = [formattedData; currentRow]; %#ok<AGROW>
                        end
                        
                        fprintf('已加载: %s | %s | %s | %s | 马力:%d | RPM:%s\n', ...
                            workStatusName, measurementName, faultSizeName, fileName, ...
                            loadHorsepower, mat2str(currentRow.RPM));
                        
                        fileCount = fileCount + 1;
                    catch ME
                        warning('文件加载失败:%s\n错误信息:%s', filePath, ME.message);
                    end
                end
            end
        end
    else
        % 普通文件夹结构：工作状态 -> 故障尺寸 -> .mat文件
        faultSizeDirs = dir(workStatusPath);
        faultSizeDirs = faultSizeDirs([faultSizeDirs.isdir]);
        faultSizeDirs = faultSizeDirs(~ismember({faultSizeDirs.name},{'.','..'}));
        
        for j = 1:length(faultSizeDirs)
            faultSizeName = faultSizeDirs(j).name;
            faultSizePath = fullfile(workStatusPath, faultSizeName);
            matFiles = dir(fullfile(faultSizePath, '*.mat'));
            
            for k = 1:length(matFiles)
                fileName = matFiles(k).name;
                filePath = fullfile(faultSizePath, fileName);
                
                [loadHorsepower, rpmFromFile] = parseFileName(fileName);
                
                % 初始化行（普通文件夹没有测量方向）
                currentRow = table();
                currentRow.WorkStatus = {workStatusName};
                currentRow.MeasurementDirection = {'N/A'}; % 普通文件夹无测量方向
                currentRow.FaultSize = {faultSizeName};
                currentRow.LoadHorsepower = loadHorsepower;
                currentRow.RPM = rpmFromFile;
                currentRow.FileName = {fileName};
                
                for v = 1:length(dataVarNames)
                    currentRow.(dataVarNames{v}) = {[]};
                end
                
                try
                    matData = load(filePath);
                    varNames = fieldnames(matData);
                    
                    for v = 1:length(varNames)
                        varName = varNames{v};
                        cleanVarName = regexprep(varName, '^X\d+_?', '');
                        
                        if strcmpi(cleanVarName, 'RPM')
                            % 如果mat文件里有RPM变量 -> 合并
                            matRPM = matData.(varName);
                            if currentRow.RPM ~= 0
                                fprintf('注意: RPM覆盖风险 (%s)\n', filePath);
                            end
                            currentRow.RPM = matRPM;
                        elseif ismember(cleanVarName, dataVarNames)
                            currentRow.(cleanVarName) = {matData.(varName)};
                        end
                    end
                    
                    if isempty(formattedData)
                        formattedData = currentRow;
                    else
                        formattedData = [formattedData; currentRow]; %#ok<AGROW>
                    end
                    
                    fprintf('已加载: %s | %s | %s | 马力:%d | RPM:%s\n', ...
                        workStatusName, faultSizeName, fileName, ...
                        loadHorsepower, mat2str(currentRow.RPM));
                    
                    fileCount = fileCount + 1;
                catch ME
                    warning('文件加载失败:%s\n错误信息:%s', filePath, ME.message);
                end
            end
        end
    end
end

% 显示整理结果
disp('数据整理完成');
disp('==============================================');
if ~isempty(formattedData)
    disp(formattedData(1:min(5, height(formattedData)), :));
end
disp('==============================================');
fprintf('总样本数: %d\n', height(formattedData));
dataColumns = setdiff(formattedData.Properties.VariableNames, reservedCols, 'stable');
fprintf('包含的工作表变量: %s\n', strjoin(dataColumns, ', '));

%% ------------ 子函数 ------------
function [loadHorsepower, rpm] = parseFileName(fileName)
[~, nameWithoutExt, ~] = fileparts(fileName);
loadHorsepower = 0; 
rpm = 0;

% 尝试匹配RPM值
rpmToken = regexp(nameWithoutExt, '(?i)\(?(\d+)\s*rpm\)?', 'tokens', 'once');
if ~isempty(rpmToken)
    rpm = str2double(rpmToken{1});
end

% 尝试匹配马力值
hpToken = regexp(nameWithoutExt, '_(\d+)', 'tokens', 'once');
if ~isempty(hpToken)
    loadHorsepower = str2double(hpToken{1});
end
end
end