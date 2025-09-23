% 数据预处理：合并源域数据集
% 设置根目录
clear
rootDir = './';
 % B站北辰single原创开发，侵权必究 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 创建保存图像和数据的文件夹
if ~exist('plots_DE', 'dir')
    mkdir('plots_DE');
end
if ~exist('plots_FE', 'dir')
    mkdir('plots_FE');
end
if ~exist('plots_BA', 'dir')
    mkdir('plots_BA'); % B站北辰single原创开发，侵权必究 % 版权所有:B站北辰single，请勿抄袭盗用
end

% 初始化结果表格
global dataInfo
dataInfo = table();
 % 代码作者:北辰single，B站同名
% 初始化数据存储表格
global timeDataTable % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
timeDataTable = table();

% 处理12kHz DE数据
processFolder('12kHz_DE_data', 'DE', 12000);

% 处理12kHz FE数据 % B站北辰single原创开发，侵权必究 % 北辰single独家开发，转载请注明出处
processFolder('12kHz_FE_data', 'FE', 12000);

% 处理48kHz DE数据
processFolder('48kHz_DE_data', 'DE', 48000);

% 处理48kHz Normal数据
processNormalData('48kHz_Normal_data', 'DE', 48000);
 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 保存结果表格
save('source_domain_info.mat', 'dataInfo'); % 北辰single独家开发，转载请注明出处
writetable(dataInfo, 'source_domain_info.csv');

% 保存时间序列数据
writetable(timeDataTable, 'time_series_data.csv');

% 显示数据统计信息
fprintf('数据总数：%d\n', height(dataInfo)); % 版权所有:B站北辰single，请勿抄袭盗用
fprintf('故障类型统计：\n'); % 北辰single独家开发，转载请注明出处
tabulate(dataInfo.FaultType);
fprintf('采样位置统计：\n');
tabulate(dataInfo.SensorPosition);
fprintf('采样频率统计：\n');
tabulate(num2str(dataInfo.SamplingFreq));

% 处理文件夹的函数 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
function processFolder(folderName, sensorPosition, samplingFreq)
    global dataInfo rootDir % 版权所有:B站北辰single，请勿抄袭盗用
    
    folderPath = fullfile(rootDir, folderName);
    
    % 处理B故障
    if exist(fullfile(folderPath, 'B'), 'dir') % 北辰single独家开发，转载请注明出处
        processFaultType(fullfile(folderPath, 'B'), 'B', sensorPosition, samplingFreq); % 代码作者:北辰single，B站同名
    end
    
    % 处理IR故障
    if exist(fullfile(folderPath, 'IR'), 'dir')
        processFaultType(fullfile(folderPath, 'IR'), 'IR', sensorPosition, samplingFreq);
    end % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
     % 北辰single独家开发，转载请注明出处
    % 处理OR故障
    if exist(fullfile(folderPath, 'OR'), 'dir')
        % 处理不同位置的OR故障
        if exist(fullfile(folderPath, 'OR', 'Centered'), 'dir')
            processFaultType(fullfile(folderPath, 'OR', 'Centered'), 'OR', sensorPosition, samplingFreq, 'Centered');
        end
        if exist(fullfile(folderPath, 'OR', 'Opposite'), 'dir') % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            processFaultType(fullfile(folderPath, 'OR', 'Opposite'), 'OR', sensorPosition, samplingFreq, 'Opposite');
        end % B站北辰single原创开发，侵权必究
        if exist(fullfile(folderPath, 'OR', 'Orthogonal'), 'dir')
            processFaultType(fullfile(folderPath, 'OR', 'Orthogonal'), 'OR', sensorPosition, samplingFreq, 'Orthogonal');
        end
    end
end

% 处理故障类型的函数 % B站北辰single原创开发，侵权必究
function processFaultType(faultPath, faultType, sensorPosition, samplingFreq, orPosition) % 代码作者:北辰single，B站同名
    global dataInfo rootDir timeDataTable
    
    % 获取故障尺寸文件夹
    faultSizeFolders = dir(faultPath);
    faultSizeFolders = faultSizeFolders([faultSizeFolders.isdir]); % 版权所有:B站北辰single，请勿抄袭盗用
    faultSizeFolders = faultSizeFolders(~ismember({faultSizeFolders.name}, {'.', '..'})); % 代码作者:北辰single，B站同名
    
    for i = 1:length(faultSizeFolders)
        faultSizeFolder = faultSizeFolders(i);
        faultSize = faultSizeFolder.name;
        
        % 获取该故障尺寸下的所有文件
        files = dir(fullfile(faultPath, faultSize, '*.mat')); % B站北辰single原创开发，侵权必究
        
        for j = 1:length(files) % B站北辰single原创开发，侵权必究
            file = files(j);
            filePath = fullfile(file.folder, file.name);
            
            % 加载.mat文件 % B站北辰single原创开发，侵权必究
            matData = load(filePath);
            
            % 提取文件中的变量
            varNames = fieldnames(matData);
             % 版权所有:B站北辰single，请勿抄袭盗用
            % 初始化变量存储
            BA_time = [];
            DE_time = [];
            FE_time = [];
            RPM = NaN; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            dataNumber = '';
            
            % 处理每个变量
            for k = 1:length(varNames) % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                varName = varNames{k};
                
                % 提取数据编号 (如 X118)
                matches = regexp(varName, '^X(\d+)_', 'tokens'); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                if ~isempty(matches)
                    dataNumber = ['X', matches{1}{1}];
                end
                
                % 分类存储不同类型的数据
                if contains(varName, '_BA_time') % 版权所有:B站北辰single，请勿抄袭盗用
                    BA_time = matData.(varName); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                elseif contains(varName, '_DE_time')
                    DE_time = matData.(varName);
                elseif contains(varName, '_FE_time')
                    FE_time = matData.(varName);
                elseif contains(varName, 'RPM')
                    RPM = matData.(varName); % 代码作者:北辰single，B站同名
                end % B站北辰single原创开发，侵权必究
            end
            
            % 提取负载信息
            loadInfo = extractLoadInfo(file.name);
            
            % 如果RPM为空，根据文件名提取 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            if isempty(RPM) || isnan(RPM)
                RPM = extractRPM(file.name);
            end % 版权所有:B站北辰single，请勿抄袭盗用
            
            % 创建新行
            newRow = {filePath, faultType, faultSize, sensorPosition, samplingFreq, loadInfo, RPM, dataNumber};
            
            % 如果是OR故障，添加位置信息
            if strcmp(faultType, 'OR') && exist('orPosition', 'var')
                newRow{end+1} = orPosition; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            else
                newRow{end+1} = 'NA';
            end % 版权所有:B站北辰single，请勿抄袭盗用
            
            % 添加数据长度信息
            newRow{end+1} = length(BA_time);
            newRow{end+1} = length(DE_time);
            newRow{end+1} = length(FE_time); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            
            % 将新行添加到表格 % 版权所有:B站北辰single，请勿抄袭盗用
            if isempty(dataInfo)
                dataInfo = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'});
            else
                tmp = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'}); % 北辰single独家开发，转载请注明出处
                dataInfo = [dataInfo; tmp];
            end
            
            % 绘制并保存图像
            plotAndSaveSignals(BA_time, DE_time, FE_time, dataNumber, faultType, faultSize, loadInfo, RPM, samplingFreq); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            
            % 存储时间序列数据到表格
            storeTimeSeriesData(BA_time, DE_time, FE_time, dataNumber, faultType, faultSize, loadInfo, RPM, samplingFreq); % 代码作者:北辰single，B站同名
        end
    end
end

% 处理正常数据的函数
function processNormalData(folderName, sensorPosition, samplingFreq) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    global dataInfo rootDir timeDataTable % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    
    folderPath = fullfile(rootDir, folderName);
    
    % 获取所有mat文件
    files = dir(fullfile(folderPath, '*.mat'));
    
    for j = 1:length(files) % 北辰single独家开发，转载请注明出处
        file = files(j);
        filePath = fullfile(file.folder, file.name); % 版权所有:B站北辰single，请勿抄袭盗用
        
        % 加载.mat文件
        matData = load(filePath);
        
        % 提取文件中的变量
        varNames = fieldnames(matData); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        
        % 初始化变量存储
        BA_time = []; % 版权所有:B站北辰single，请勿抄袭盗用
        DE_time = [];
        FE_time = [];
        RPM = NaN;
        dataNumber = ''; % B站北辰single原创开发，侵权必究
        
        % 处理每个变量
        for k = 1:length(varNames) % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            varName = varNames{k};
            
            % 提取数据编号 (如 X118)
            matches = regexp(varName, '^X(\d+)_', 'tokens');
            if ~isempty(matches)
                dataNumber = ['X', matches{1}{1}]; % B站北辰single原创开发，侵权必究
            end
            
            % 分类存储不同类型的数据 % 版权所有:B站北辰single，请勿抄袭盗用
            if contains(varName, '_BA_time')
                BA_time = matData.(varName);
            elseif contains(varName, '_DE_time')
                DE_time = matData.(varName);
            elseif contains(varName, '_FE_time')
                FE_time = matData.(varName);
            elseif contains(varName, 'RPM') % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
                RPM = matData.(varName); % 北辰single独家开发，转载请注明出处
            end
        end
        
        % 提取负载信息
        loadInfo = extractLoadInfo(file.name);
         % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 如果RPM为空，根据文件名提取 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        if isempty(RPM) || isnan(RPM)
            RPM = extractRPM(file.name);
        end
        
        % 创建新行 % 代码作者:北辰single，B站同名
        newRow = {filePath, 'N', '0', sensorPosition, samplingFreq, loadInfo, RPM, dataNumber, 'NA', length(BA_time), length(DE_time), length(FE_time)}; % 代码作者:北辰single，B站同名
        
        % 将新行添加到表格
        if isempty(dataInfo)
            dataInfo = cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'});
        else
            dataInfo = [dataInfo; cell2table(newRow, 'VariableNames', {'FilePath', 'FaultType', 'FaultSize', 'SensorPosition', 'SamplingFreq', 'Load', 'RPM', 'DataNumber', 'ORPosition', 'BA_Length', 'DE_Length', 'FE_Length'})]; % B站北辰single原创开发，侵权必究 % 版权所有:B站北辰single，请勿抄袭盗用
        end
        
        % 绘制并保存图像
        plotAndSaveSignals(BA_time, DE_time, FE_time, dataNumber, 'N', '0', loadInfo, RPM, samplingFreq);
        
        % 存储时间序列数据到表格
        storeTimeSeriesData(BA_time, DE_time, FE_time, dataNumber, 'N', '0', loadInfo, RPM, samplingFreq);
    end
end
 % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
% 从文件名提取负载信息
function loadInfo = extractLoadInfo(fileName)
    if contains(fileName, '_0')
        loadInfo = 0;
    elseif contains(fileName, '_1')
        loadInfo = 1; % B站北辰single原创开发，侵权必究
    elseif contains(fileName, '_2')
        loadInfo = 2; % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    elseif contains(fileName, '_3')
        loadInfo = 3;
    else
        loadInfo = NaN;
    end
end

% 从文件名提取RPM信息 % 代码作者:北辰single，B站同名
function rpm = extractRPM(fileName) % 版权所有:B站北辰single，请勿抄袭盗用
    % 检查文件名中是否包含RPM信息
    matches = regexp(fileName, '\((\d+)rpm\)', 'tokens');
    if ~isempty(matches)
        rpm = str2double(matches{1}{1});
    else
        % 如果文件名中没有RPM信息，根据负载设置默认值 % 北辰single独家开发，转载请注明出处
        if contains(fileName, '_0') % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
            rpm = 1797;  % 默认值，根据题目说明
        elseif contains(fileName, '_1')
            rpm = 1772;  % 默认值，根据题目说明
        elseif contains(fileName, '_2')
            rpm = 1750;  % 默认值，根据题目说明
        elseif contains(fileName, '_3')
            rpm = 1730;  % 默认值，根据题目说明
        else
            rpm = NaN; % 版权所有:B站北辰single，请勿抄袭盗用 % 代码作者:北辰single，B站同名
        end
    end
end

% 绘制并保存信号波形
function plotAndSaveSignals(BA_time, DE_time, FE_time, dataNumber, faultType, faultSize, loadInfo, RPM, samplingFreq)
    % 计算采样时间 % 版权所有:B站北辰single，请勿抄袭盗用
    if ~isempty(BA_time)
        Ts_BA = 1/samplingFreq;
        t_BA = (0:length(BA_time)-1) * Ts_BA; % 代码作者:北辰single，B站同名
        
        % 绘制BA信号
        figure('visible', 'off');
        plot(t_BA, BA_time); % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        title(sprintf('%s - %s - FaultSize %s - Load %d - RPM %.0f - BA Signal', dataNumber, faultType, faultSize, loadInfo, RPM));
        xlabel('Time (s)');
        ylabel('Amplitude'); % 北辰single独家开发，转载请注明出处
        grid on;
        
        % 保存图像，300dpi
        filename = sprintf('plots_BA/%s_%s_size%s_load%d_rpm%.0f_BA.png', dataNumber, faultType, faultSize, loadInfo, RPM);
        print(filename, '-dpng', '-r300');
        close; % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
    end
    
    if ~isempty(DE_time)
        Ts_DE = 1/samplingFreq; % 北辰single独家开发，转载请注明出处
        t_DE = (0:length(DE_time)-1) * Ts_DE;
         % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 绘制DE信号
        figure('visible', 'off');
        plot(t_DE, DE_time);
        title(sprintf('%s - %s - FaultSize %s - Load %d - RPM %.0f - DE Signal', dataNumber, faultType, faultSize, loadInfo, RPM));
        xlabel('Time (s)'); % 代码作者:北辰single，B站同名
        ylabel('Amplitude');
        grid on;
         % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        % 保存图像，300dpi
        filename = sprintf('plots_DE/%s_%s_size%s_load%d_rpm%.0f_DE.png', dataNumber, faultType, faultSize, loadInfo, RPM);
        print(filename, '-dpng', '-r300');
        close;
    end
    
    if ~isempty(FE_time) % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        Ts_FE = 1/samplingFreq;
        t_FE = (0:length(FE_time)-1) * Ts_FE;
        
        % 绘制FE信号
        figure('visible', 'off');
        plot(t_FE, FE_time);
        title(sprintf('%s - %s - FaultSize %s - Load %d - RPM %.0f - FE Signal', dataNumber, faultType, faultSize, loadInfo, RPM));
        xlabel('Time (s)'); % 版权所有:B站北辰single，请勿抄袭盗用
        ylabel('Amplitude'); % B站北辰single原创开发，侵权必究
        grid on;
        
        % 保存图像，300dpi
        filename = sprintf('plots_FE/%s_%s_size%s_load%d_rpm%.0f_FE.png', dataNumber, faultType, faultSize, loadInfo, RPM);
        print(filename, '-dpng', '-r300');
        close;
    end % 代码作者:北辰single，B站同名
end % B站北辰single原创开发，侵权必究

% 存储时间序列数据到表格
function storeTimeSeriesData(BA_time, DE_time, FE_time, dataNumber, faultType, faultSize, loadInfo, RPM, samplingFreq)
    global timeDataTable
     % 代码作者:北辰single，B站同名
    % 由于时间序列数据可能很长，我们只存储每个信号的基本统计信息
    % 如果需要原始数据，可以单独存储或者修改此函数
    
    % BA信号统计信息 % 北辰single独家开发，转载请注明出处
    if ~isempty(BA_time)
        BA_mean = mean(BA_time);
        BA_std = std(BA_time);
        BA_min = min(BA_time); % 唯一原创作者:B站北辰single，原创地址：https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        BA_max = max(BA_time);
        BA_rms = sqrt(mean(BA_time.^2));
        BA_kurtosis = kurtosis(BA_time);
        BA_skewness = skewness(BA_time);
    else
        BA_mean = NaN; % 北辰single独家开发，转载请注明出处
        BA_std = NaN;
        BA_min = NaN;
        BA_max = NaN; % 版权所有:B站北辰single，请勿抄袭盗用
        BA_rms = NaN;
        BA_kurtosis = NaN;
        BA_skewness = NaN; % 版权所有:B站北辰single，请勿抄袭盗用
    end
    
    % DE信号统计信息
    if ~isempty(DE_time)
        DE_mean = mean(DE_time); % 版权所有:B站北辰single，请勿抄袭盗用
        DE_std = std(DE_time);
        DE_min = min(DE_time);
        DE_max = max(DE_time); % B站北辰single原创开发，侵权必究
        DE_rms = sqrt(mean(DE_time.^2));
        DE_kurtosis = kurtosis(DE_time);
        DE_skewness = skewness(DE_time);
    else
        DE_mean = NaN;
        DE_std = NaN;
        DE_min = NaN; % 北辰single独家开发，转载请注明出处 % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
        DE_max = NaN;
        DE_rms = NaN;
        DE_kurtosis = NaN;
        DE_skewness = NaN;
    end
    
    % FE信号统计信息 % 版权所有:B站北辰single，请勿抄袭盗用
    if ~isempty(FE_time) % B站北辰single原创开发，侵权必究
        FE_mean = mean(FE_time);
        FE_std = std(FE_time);
        FE_min = min(FE_time);
        FE_max = max(FE_time);
        FE_rms = sqrt(mean(FE_time.^2));
        FE_kurtosis = kurtosis(FE_time);
        FE_skewness = skewness(FE_time); % 北辰single独家开发，转载请注明出处
    else
        FE_mean = NaN; % 代码作者:北辰single，B站同名
        FE_std = NaN;
        FE_min = NaN;
        FE_max = NaN;
        FE_rms = NaN;
        FE_kurtosis = NaN;
        FE_skewness = NaN;
    end
     % 北辰single独家开发，转载请注明出处
    % 创建表格行
    newRow = {dataNumber, faultType, faultSize, loadInfo, RPM, samplingFreq, ... % 原创代码:B站北辰single，更多内容请访问https://www.yuque.com/u42168770/qv6z0d/vyarogroqkyanugb
              BA_mean, BA_std, BA_min, BA_max, BA_rms, BA_kurtosis, BA_skewness, ...
              DE_mean, DE_std, DE_min, DE_max, DE_rms, DE_kurtosis, DE_skewness, ...
              FE_mean, FE_std, FE_min, FE_max, FE_rms, FE_kurtosis, FE_skewness};
           % 北辰single独家开发，转载请注明出处
    % 列名
    varNames = {'DataNumber', 'FaultType', 'FaultSize', 'Load', 'RPM', 'SamplingFreq', ...
                'BA_Mean', 'BA_Std', 'BA_Min', 'BA_Max', 'BA_RMS', 'BA_Kurtosis', 'BA_Skewness', ...
                'DE_Mean', 'DE_Std', 'DE_Min', 'DE_Max', 'DE_RMS', 'DE_Kurtosis', 'DE_Skewness', ...
                'FE_Mean', 'FE_Std', 'FE_Min', 'FE_Max', 'FE_RMS', 'FE_Kurtosis', 'FE_Skewness'}; % 代码作者:北辰single，B站同名
    
    % 添加到表格 % B站北辰single原创开发，侵权必究
    if isempty(timeDataTable)
        timeDataTable = cell2table(newRow, 'VariableNames', varNames);
    else
        timeDataTable = [timeDataTable; cell2table(newRow, 'VariableNames', varNames)];
    end
end