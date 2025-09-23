clc; clear; close all;

% 根目录路径
basePath = 'E:\Forest\Desktop\数学建模E题\代码参考\mat数据集\源域数据集\48kHz_Normal_data';
formattedData = myFormatFlat(basePath);
% 保存整理后的数据
save('48kHz_Normal_data.mat', 'formattedData', '-v7.3');


%% 下面是子函数
function formattedData = myFormatFlat(basePath)
% 初始化主表格
formattedData = table();
fileCount = 1;

% 定义元数据列
reservedCols = {'WorkStatus', 'FaultSize', 'LoadHorsepower', 'RPM', 'FileName'};

% 收集所有变量名
allVarNames = containers.Map();
fprintf('扫描变量名...\n');

% 直接获取根目录下的所有MAT文件
matFiles = dir(fullfile(basePath, '*.mat'));

% 第一遍扫描：收集所有变量名
for k = 1:length(matFiles)
    fileName = matFiles(k).name;
    filePath = fullfile(basePath, fileName);
    
    try
        varInfo = whos('-file', filePath);
        for v = 1:length(varInfo)
            varName = varInfo(v).name;
            cleanVarName = regexprep(varName, '^X\d+_?', '');
            
            % 跳过保留列
            if isempty(cleanVarName) || ismember(cleanVarName, reservedCols)
                continue;
            end
            
            % 添加到变量名集合
            if ~isKey(allVarNames, cleanVarName)
                allVarNames(cleanVarName) = true;
            end
        end
    catch ME
        warning('文件扫描失败: %s\n错误信息:%s', filePath, ME.message);
    end
end

cleanVarNames = keys(allVarNames);
dataVarNames = setdiff(cleanVarNames, reservedCols, 'stable');
fprintf('发现 %d 个唯一数据列\n', length(dataVarNames));

% 第二遍：加载数据
fprintf('开始加载数据...\n');
for k = 1:length(matFiles)
    fileName = matFiles(k).name;
    filePath = fullfile(basePath, fileName);
    
    % 解析文件名中的元数据
    [loadHorsepower, rpmFromFile] = parseFileName(fileName);
    
    % 初始化行
    currentRow = table();
    currentRow.WorkStatus = {'Normal'};      % 正常
    currentRow.FaultSize = {'Normal'};      % 正常
    currentRow.LoadHorsepower = loadHorsepower;
    currentRow.RPM = rpmFromFile;
    currentRow.FileName = {fileName};
    
    % 初始化数据列为空
    for v = 1:length(dataVarNames)
        currentRow.(dataVarNames{v}) = {[]};
    end
    
    try
        % 加载MAT文件数据
        matData = load(filePath);
        varNames = fieldnames(matData);
        
        % 处理文件中的变量
        for v = 1:length(varNames)
            varName = varNames{v};
            cleanVarName = regexprep(varName, '^X\d+_?', '');
            
            if strcmpi(cleanVarName, 'RPM')
                % 合并MAT文件中的RPM值
                matRPM = matData.(varName);
                if currentRow.RPM ~= 0
                    fprintf('注意: RPM覆盖风险 (%s)\n', filePath);
                end
                currentRow.RPM = matRPM;
            elseif ismember(cleanVarName, dataVarNames)
                currentRow.(cleanVarName) = {matData.(varName)};
            end
        end
        
        % 添加到主表格
        if isempty(formattedData)
            formattedData = currentRow;
        else
            formattedData = [formattedData; currentRow]; %#ok<AGROW>
        end
        
        fprintf('已加载: %s | 马力:%d | RPM:%s\n', ...
            fileName, loadHorsepower, mat2str(currentRow.RPM));
        
        fileCount = fileCount + 1;
    catch ME
        warning('文件加载失败:%s\n错误信息:%s', filePath, ME.message);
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
end

%% ------------ 子函数 ------------
function [loadHorsepower, rpm] = parseFileName(fileName)
[~, nameWithoutExt, ~] = fileparts(fileName);
loadHorsepower = 0; 
rpm = 0;

% 尝试匹配RPM值 - 增强模式匹配
rpmToken = regexp(nameWithoutExt, '(?i)[_$$]?(\d+)\s*rpm[$$]?', 'tokens', 'once');
if ~isempty(rpmToken)
    rpm = str2double(rpmToken{1});
end

% 尝试匹配马力值 - 增强模式匹配
hpToken = regexp(nameWithoutExt, '(?i)[_\-](\d+)[_\-]', 'tokens', 'once');
if ~isempty(hpToken)
    loadHorsepower = str2double(hpToken{1});
else
    % 备选匹配模式：文件名末尾的数字
    hpTokenAlt = regexp(nameWithoutExt, '(?i)[_\-](\d+)$', 'tokens', 'once');
    if ~isempty(hpTokenAlt)
        loadHorsepower = str2double(hpTokenAlt{1});
    end
end
end