%% 测试结果保存和报告生成
clear;
clc;

% 首先加载之前的结果数据
resultDir = fullfile('.', '问题3鲁棒迁移学习结果');

fprintf('正在测试结果保存...\n');

% 创建一个简化的测试结果结构
finalResults = struct();
finalResults.params = struct('numClasses', 4, 'domainAdaptationMethods', {{'None', 'CORAL', 'MMD'}}, ...
    'ensembleSize', 3, 'confidenceThreshold', 0.7);
finalResults.sourceData = struct('features', rand(100, 10), 'labels', randi(4, 100, 1), ...
    'labelNames', {{'正常', '内圈故障', '外圈故障', '滚动体故障'}});
finalResults.targetData = struct('features', rand(50, 10), 'fileNames', {cellstr(char('A':'P'))});
finalResults.bestMethod = 'None';
finalResults.finalConfidence = rand(50, 1);
finalResults.isSimulated = true;

% 创建简单的结果表格
resultTable = table();
for i = 1:16
    fileName = sprintf('%c.mat', char('A' + i - 1));
    predictedClass = finalResults.sourceData.labelNames{randi(4)};
    confidence = rand();
    voteRatio = rand();
    sampleCount = randi(10, 1);
    method = 'None';

    newRow = table({fileName}, {predictedClass}, confidence, voteRatio, ...
        sampleCount, {method}, ...
        'VariableNames', {'FileName', 'PredictedClass', 'Confidence', 'VoteRatio', 'SampleCount', 'Method'});
    resultTable = [resultTable; newRow];
end

finalResults.resultTable = resultTable;

% 测试保存
try
    save(fullfile(resultDir, '鲁棒迁移学习完整结果.mat'), 'finalResults', '-v7.3');
    fprintf('✅ 结果保存成功\n');
catch ME
    fprintf('❌ 保存失败: %s\n', ME.message);
end

% 测试报告生成
try
    generateTestReport(finalResults, resultDir);
    fprintf('✅ 报告生成成功\n');
catch ME
    fprintf('❌ 报告生成失败: %s\n', ME.message);
end

fprintf('测试完成！\n');

%% 简化的报告生成函数
function generateTestReport(results, resultDir)
    reportFile = fullfile(resultDir, '鲁棒迁移学习详细报告.txt');
    fid = fopen(reportFile, 'w');

    fprintf(fid, '高速列车轴承智能故障诊断 - 鲁棒迁移学习详细报告\n');
    fprintf(fid, '生成时间: %s\n', datestr(now));
    fprintf(fid, '====================================================\n\n');

    % 1. 实验配置
    fprintf(fid, '=== 实验配置 ===\n');
    fprintf(fid, '域适应方法: %s\n', strjoin(results.params.domainAdaptationMethods, ', '));
    fprintf(fid, '集成模型数量: %d\n', results.params.ensembleSize);
    fprintf(fid, '置信度阈值: %.3f\n', results.params.confidenceThreshold);
    if results.isSimulated
        fprintf(fid, '数据类型: 模拟数据\n');
    else
        fprintf(fid, '数据类型: 真实数据\n');
    end

    % 2. 数据信息
    fprintf(fid, '\n=== 数据信息 ===\n');
    fprintf(fid, '源域样本数: %d\n', size(results.sourceData.features, 1));
    fprintf(fid, '目标域样本数: %d\n', size(results.targetData.features, 1));
    fprintf(fid, '特征维度: %d\n', size(results.sourceData.features, 2));
    fprintf(fid, '类别数量: %d\n', results.params.numClasses);
    fprintf(fid, '类别名称: %s\n', strjoin(results.sourceData.labelNames, ', '));

    % 3. 预测结果统计
    fprintf(fid, '\n=== 预测结果统计 ===\n');
    fprintf(fid, '目标文件数量: %d\n', height(results.resultTable));
    finalConf_vec = results.finalConfidence(:);
    fprintf(fid, '平均置信度: %.4f (%.2f%%)\n', mean(finalConf_vec), mean(finalConf_vec)*100);
    fprintf(fid, '置信度标准差: %.4f\n', std(finalConf_vec));
    fprintf(fid, '最低置信度: %.4f\n', min(finalConf_vec));
    fprintf(fid, '最高置信度: %.4f\n', max(finalConf_vec));

    highConfRatio = sum(finalConf_vec > results.params.confidenceThreshold) / length(finalConf_vec);
    fprintf(fid, '高置信度预测比例: %.2f%%\n', highConfRatio * 100);

    % 4. 类别分布
    fprintf(fid, '\n=== 预测类别分布 ===\n');
    classNames = results.sourceData.labelNames;
    for i = 1:length(classNames)
        count = sum(strcmp(results.resultTable.PredictedClass, classNames{i}));
        percentage = count / height(results.resultTable) * 100;
        fprintf(fid, '%s: %d个文件 (%.1f%%)\n', classNames{i}, count, percentage);
    end

    % 5. 详细预测结果（前10个文件）
    fprintf(fid, '\n=== 详细预测结果（前10个文件）===\n');
    fprintf(fid, '文件名\t\t\t预测类别\t\t置信度\t投票比例\t样本数\n');
    fprintf(fid, '---------------------------------------------------------------\n');
    numToShow = min(10, height(results.resultTable));
    for i = 1:numToShow
        fprintf(fid, '%s\t%s\t\t%.3f\t%.3f\t\t%d\n', ...
            results.resultTable.FileName{i}, ...
            results.resultTable.PredictedClass{i}, ...
            results.resultTable.Confidence(i), ...
            results.resultTable.VoteRatio(i), ...
            results.resultTable.SampleCount(i));
    end

    fprintf(fid, '\n====================================================\n');
    fprintf(fid, '报告生成完成\n');

    fclose(fid);
end