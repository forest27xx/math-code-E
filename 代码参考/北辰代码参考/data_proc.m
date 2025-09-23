% 数据预处理：合并源域数据集
% 设置根目录
clear % 代码作者:北辰single，B站同名
rootDir = './'; % 版权所有:B站北辰single，请勿抄袭盗用

% 初始化结果表格
global dataInfo
dataInfo = table();
 % 北辰single独家开发，转载请注明出处
% 处理12kHz DE数据
processFolder('12kHz_DE_data', 'DE', 12000);

% 处理12kHz FE数据 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
processFolder('12kHz_FE_data', 'FE', 12000);

% 处理48kHz DE数据
processFolder('48kHz_DE_data', 'DE', 48000); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb

% 处理48kHz Normal数据 % 版权所有:B站北辰single，请勿抄袭盗用
processNormalData('48kHz_Normal_data', 'DE', 48000);

% 保存结果表格
save('source_domain_info.mat', 'dataInfo');
writetable(dataInfo, 'source_domain_info.csv');
 % B站北辰single原创开发，侵权必究
% 显示数据统计信息 % 北辰single独家开发，转载请注明出处
fprintf('数据总数：%d\n', height(dataInfo));
fprintf('故障类型统计：\n');
tabulate(dataInfo.FaultType);
fprintf('采样位置统计：\n');
tabulate(dataInfo.SensorPosition);
fprintf('采样频率统计：\n');
tabulate(num2str(dataInfo.SamplingFreq));

% 处理文件夹的函数 % 北辰single独家开发，转载请注明出处 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
function processFolder(folderName, sensorPosition, samplingFreq)
    global dataInfo rootDir
    
    folderPath = fullfile(rootDir, folderName);
    
    % 处理B故障
    if exist(fullfile(folderPath, 'B'), 'dir')
        processFaultType(fullfile(folderPath, 'B'), 'B', sensorPosition, samplingFreq); % 北辰single独家开发，转载请注明出处
    end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    % 处理IR故障
    if exist(fullfile(folderPath, 'IR'), 'dir')
        processFaultType(fullfile(folderPath, 'IR'), 'IR', sensorPosition, samplingFreq);
    end
     % B站北辰single原创开发，侵权必究
    % 处理OR故障
    if exist(fullfile(folderPath, 'OR'), 'dir')
        % 处理不同位置的OR故障 % B站北辰single原创开发，侵权必究
        if exist(fullfile(folderPath, 'OR', 'Centered'), 'dir')
            processFaultType(fullfile(folderPath, 'OR', 'Centered'), 'OR', sensorPosition, samplingFreq, 'Centered');
        end
        if exist(fullfile(folderPath, 'OR', 'Opposite'), 'dir')
            processFaultType(fullfile(folderPath, 'OR', 'Opposite'), 'OR', sensorPosition, samplingFreq, 'Opposite');
        end
        if exist(fullfile(folderPath, 'OR', 'Orthogonal'), 'dir') % B站北辰single原创开发，侵权必究
            processFaultType(fullfile(folderPath, 'OR', 'Orthogonal'), 'OR', sensorPosition, samplingFreq, 'Orthogonal'); % 北辰single独家开发，转载请注明出处
        end
    end
end

% 处理故障类型的函数
function processFaultType(faultPath, faultType, sensorPosition, samplingFreq, orPosition) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    global dataInfo rootDir
     % 代码作者:北辰single，B站同名
    % 获取故障尺寸文件夹
    faultSizeFolders = dir(faultPath);
    faultSizeFolders = faultSizeFolders([faultSizeFolders.isdir]);
    faultSizeFolders = faultSizeFolders(~ismember({faultSizeFolders.name}, {'.', '..'}));
    
    for i = 1:length(faultSizeFolders) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        faultSizeFolder = faultSizeFolders(i);
        faultSize = faultSizeFolder.name; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        % 获取该故障尺寸下的所有文件
        files = dir(fullfile(faultPath, faultSize, '*.mat'));
        
        for j = 1:length(files)
            file = files(j); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            filePath = fullfile(file.folder, file.name);
            
            % 加载.mat文件
            matData = load(filePath); % 版权所有:B站北辰single，请勿抄袭盗用
            
            % 提取文件中的变量
            varNames = fieldnames(matData);
            
            % 初始化变量存储
            BA_time = []; % B站北辰single原创开发，侵权必究
            DE_time = [];
            FE_time = [];
            RPM = NaN;
            dataNumber = ''; % 版权所有:B站北辰single，请勿抄袭盗用
            
            % 处理每个变量
            for k = 1:length(varNames)
                varName = varNames{k}; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                
                % 提取数据编号 (如 X118)
                matches = regexp(varName, '^X(\d+)_', 'tokens');
                if ~isempty(matches)
                    dataNumber = ['X', matches{1}{1}];
                end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                
                % 分类存储不同类型的数据
                if contains(varName, '_BA_time') % 北辰single独家开发，转载请注明出处
                    BA_time = matData.(varName);
                elseif contains(varName, '_DE_time')
                    DE_time = matData.(varName);
                elseif contains(varName, '_FE_time')
                    FE_time = matData.(varName);
                elseif contains(varName, 'RPM')
                    RPM = matData.(varName); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                end
            end
             % 代码作者:北辰single，B站同名
            % 提取负载信息
            loadInfo = extractLoadInfo(file.name);
            
            % 如果RPM为空，根据文件名提取
            if isempty(RPM) || isnan(RPM)
                RPM = extractRPM(file.name);
            end % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 代码作者:北辰single，B站同名
            
            % 创建新行
            newRow = {filePath, faultType, faultSize, sensorPosition, samplingFreq, loadInfo, RPM, dataNumber};
            
            % 如果是OR故障，添加位置信息
            if strcmp(faultType, 'OR') && exist('orPosition', 'var')
                newRow{end+1} = orPosition;
            else % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                newRow{end+1} = 'NA'; % B站北辰single原创开发，侵权必究
            end
            
            % 添加数据长度信息
            newRow{end+1} = length(BA_time);
            newRow{end+1} = length(DE_time); % 北辰single独家开发，转载请注明出处
            newRow{end+1} = length(FE_time);
            
            % 将新行添加到表格
            if isempty(dataInfo)
                dataInfo = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'}); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            else
                tmp = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'});
                dataInfo = [dataInfo;tmp ];
            end
        end % 北辰single独家开发，转载请注明出处
    end
end
 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 处理正常数据的函数
function processNormalData(folderName, sensorPosition, samplingFreq)
    global dataInfo rootDir % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    folderPath = fullfile(rootDir, folderName);
    
    % 获取所有mat文件
    files = dir(fullfile(folderPath, '*.mat'));
    
    for j = 1:length(files) % B站北辰single原创开发，侵权必究
        file = files(j);
        filePath = fullfile(file.folder, file.name);
         % B站北辰single原创开发，侵权必究
        % 加载.mat文件
        matData = load(filePath);
        
        % 提取文件中的变量
        varNames = fieldnames(matData);
         % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 初始化变量存储
        BA_time = [];
        DE_time = [];
        FE_time = [];
        RPM = NaN;
        dataNumber = ''; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 代码作者:北辰single，B站同名
        
        % 处理每个变量
        for k = 1:length(varNames)
            varName = varNames{k};
            
            % 提取数据编号 (如 X118)
            matches = regexp(varName, '^X(\d+)_', 'tokens');
            if ~isempty(matches)
                dataNumber = ['X', matches{1}{1}];
            end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 北辰single独家开发，转载请注明出处
            
            % 分类存储不同类型的数据
            if contains(varName, '_BA_time')
                BA_time = matData.(varName);
            elseif contains(varName, '_DE_time')
                DE_time = matData.(varName); % B站北辰single原创开发，侵权必究
            elseif contains(varName, '_FE_time') % 版权所有:B站北辰single，请勿抄袭盗用
                FE_time = matData.(varName);
            elseif contains(varName, 'RPM')
                RPM = matData.(varName);
            end
        end
         % 北辰single独家开发，转载请注明出处
        % 提取负载信息
        loadInfo = extractLoadInfo(file.name);
         % 代码作者:北辰single，B站同名
        % 如果RPM为空，根据文件名提取
        if isempty(RPM) || isnan(RPM)
            RPM = extractRPM(file.name); % 代码作者:北辰single，B站同名
        end
        
        % 创建新行 % 代码作者:北辰single，B站同名
        newRow = {filePath, 'N', '0', sensorPosition, samplingFreq, loadInfo, RPM, dataNumber, 'NA', length(BA_time), length(DE_time), length(FE_time)};
        
        % 将新行添加到表格
        if isempty(dataInfo)
            dataInfo = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'});
        else
            dataInfo = [dataInfo; cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'})]; % B站北辰single原创开发，侵权必究
        end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    end
end

% 从文件名提取负载信息
function loadInfo = extractLoadInfo(fileName)
    if contains(fileName, '_0')
        loadInfo = 0;
    elseif contains(fileName, '_1')
        loadInfo = 1; % 代码作者:北辰single，B站同名 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    elseif contains(fileName, '_2')
        loadInfo = 2;
    elseif contains(fileName, '_3')
        loadInfo = 3;
    else
        loadInfo = NaN;
    end
end % 版权所有:B站北辰single，请勿抄袭盗用
 % 代码作者:北辰single，B站同名
% 从文件名提取RPM信息
function rpm = extractRPM(fileName)
    % 检查文件名中是否包含RPM信息
    matches = regexp(fileName, '\((\d+)rpm\)', 'tokens');
    if ~isempty(matches)
        rpm = str2double(matches{1}{1});
    else % 版权所有:B站北辰single，请勿抄袭盗用
        % 如果文件名中没有RPM信息，根据负载设置默认值 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        if contains(fileName, '_0')
            rpm = 1797;  % 默认值，根据题目说明
        elseif contains(fileName, '_1')
            rpm = 1772;  % 默认值，根据题目说明
        elseif contains(fileName, '_2')
            rpm = 1750;  % 默认值，根据题目说明 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        elseif contains(fileName, '_3') % 代码作者:北辰single，B站同名
            rpm = 1730;  % 默认值，根据题目说明
        else
            rpm = NaN;
        end
    end
end % B站北辰single原创开发，侵权必究 % 代码作者:北辰single，B站同名
