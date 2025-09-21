classdef OptimizationApp < matlab.apps.AppBase
  
  % Properties that correspond to app components
  properties (Access = public)
    UIFigure                     matlab.ui.Figure
    MainGridLayout               matlab.ui.container.GridLayout
    
    % Panels
    OptDefPanel                  matlab.ui.container.Panel
    ParamRangePanel              matlab.ui.container.Panel
    ResultsPanel                 matlab.ui.container.Panel
    
    % Optimization Definition Components
    FatigueLifeCheckBox          matlab.ui.control.CheckBox
    BendingStrengthCheckBox      matlab.ui.control.CheckBox
    GearVolumeCheckBox           matlab.ui.control.CheckBox
    ContactRatioCheckBox         matlab.ui.control.CheckBox
    MeshingStiffnessCheckBox     matlab.ui.control.CheckBox
    
    % Parameter Range Components
    PinionTeethNumEditField      matlab.ui.control.NumericEditField
    GearTeethNumEditField        matlab.ui.control.NumericEditField
    NormalModulusEditField       matlab.ui.control.NumericEditField
    FaceWidthEditField           matlab.ui.control.NumericEditField
    PressureAngleEditField       matlab.ui.control.NumericEditField
    HelixAngleEditField          matlab.ui.control.NumericEditField
    PredictionMethodDropDown     matlab.ui.control.DropDown
    AlgorithmDropDown            matlab.ui.control.DropDown
    
    % Results & Actions Components
    StartOptimizationButton      matlab.ui.control.Button
    ResultsTextArea              matlab.ui.control.TextArea
    ParetoFrontButton            matlab.ui.control.Button
    
    % Pareto Plot Figure (initially hidden)
    ParetoPlotFigure             matlab.ui.Figure
    ParetoAxes                   matlab.ui.control.UIAxes
  end
  
  % Callbacks that handle component events
  methods (Access = private)
    
    % Button pushed function for StartOptimizationButton
    function StartOptimizationButtonPushed(app, ~)
      % 1. 显示"正在计算..."
      app.ResultsTextArea.Value = {'正在执行计算...'};
      drawnow;
      % 2. (示例) 暂停几秒钟模拟计算过程
      pause(1.5);
      
      % 3. 显示模拟的计算结果
      results = { ...
        '最优解：';
        '[4, 36, 22.712, 24.633]';
        '';
        '最优值：';
        '[0.66, 0.625]';
        };
      
      app.ResultsTextArea.Value = results;
    end
    
    % Button pushed function for ParetoFrontButton
    function ParetoFrontButtonPushed(app, ~)
      % --- 直接显示图片 ---
      try
        % 定义图片文件名
        imageFileName = '1.png';
        
        % **重要提示**: 请确保图片文件 '1.png'
        % 与此App文件在同一个文件夹中。
        img = imread(imageFileName);
        [imgHeight, imgWidth, ~] = size(img);
        
        % 动态调整窗口和坐标轴大小以匹配图片尺寸，确保清晰度
        % 为窗口边框和标题栏增加一些边距
        figureWidth = imgWidth ;
        figureHeight = imgHeight ; % 为标题栏留出额外空间
        
        % 更新图窗和坐标轴的位置与大小
        app.ParetoPlotFigure.Position = [300 300 figureWidth figureHeight];
        app.ParetoAxes.Position = [10 10 imgWidth imgHeight];
        
        % 在ParetoAxes中显示图片
        imshow(img, 'Parent', app.ParetoAxes);
        
        % 使图窗可见并提到最前
        app.ParetoPlotFigure.Visible = 'on';
        figure(app.ParetoPlotFigure);
        
        % 调整坐标轴以适应图片，并移除刻度
        app.ParetoAxes.Visible = 'on';
        app.ParetoAxes.XTick = [];
        app.ParetoAxes.YTick = [];
        title(app.ParetoAxes, 'Pareto Front Optimization Results');
        
      catch ME
        % 如果图片加载失败，显示错误信息
        app.ParetoPlotFigure.Visible = 'on';
        figure(app.ParetoPlotFigure);
        cla(app.ParetoAxes, 'reset');
        msg = {'图片加载失败！', ...
          '请确认:', ...
          ['1. 图片文件`' imageFileName '`存在。'], ...
          '2. 该文件与App在同一个文件夹中。', ...
          ['错误信息: ' ME.message]};
        text(app.ParetoAxes, 0.5, 0.5, msg, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle');
      end
    end
  end
  
  % Component initialization
  methods (Access = private)
    
    % Create UIFigure and components
    function createComponents(app)
      % Create UIFigure
      app.UIFigure = uifigure('Visible', 'off');
      app.UIFigure.Position = [100 100 700 400];
      app.UIFigure.Name = '齿轮设计参数优化程序';
      
      % Create MainGridLayout
      app.MainGridLayout = uigridlayout(app.UIFigure);
      app.MainGridLayout.ColumnWidth = {'1.1x', '1.3x', '1.5x'};
      app.MainGridLayout.RowHeight = {'1x', '8x'};
      app.MainGridLayout.ColumnSpacing = 5;
      app.MainGridLayout.RowSpacing = 5;
      app.MainGridLayout.Padding = [5 5 5 5];
      
      % Create Title Labels
      titleLabel1 = uilabel(app.MainGridLayout);
      titleLabel1.Layout.Row = 1;
      titleLabel1.Layout.Column = 1;
      titleLabel1.Text = '优化问题定义';
      titleLabel1.FontSize = 16;
      titleLabel1.FontWeight = 'bold';
      titleLabel1.HorizontalAlignment = 'center';
      
      titleLabel2 = uilabel(app.MainGridLayout);
      titleLabel2.Layout.Row = 1;
      titleLabel2.Layout.Column = 2;
      titleLabel2.Text = '参数范围';
      titleLabel2.FontSize = 16;
      titleLabel2.FontWeight = 'bold';
      titleLabel2.HorizontalAlignment = 'center';
      
      % --- LEFT PANEL (Optimization Definition) ---
      app.OptDefPanel = uipanel(app.MainGridLayout);
      app.OptDefPanel.Layout.Row = 2;
      app.OptDefPanel.Layout.Column = 1;
      app.OptDefPanel.BorderType = 'none';
      
      uilabel(app.OptDefPanel, 'Text', '优化目标:', 'Position', [10 300 100 22]);
      app.FatigueLifeCheckBox = uicheckbox(app.OptDefPanel, 'Text', '疲劳寿命', 'Position', [25 275 100 22]);
      app.BendingStrengthCheckBox = uicheckbox(app.OptDefPanel, 'Text', '齿轮接触疲劳强度', 'Position', [25 250 150 22]);
      app.GearVolumeCheckBox = uicheckbox(app.OptDefPanel, 'Text', '齿轮体积', 'Position', [25 225 100 22]);
      
      uilabel(app.OptDefPanel, 'Text', '约束条件:', 'Position', [10 190 100 22]);
      app.ContactRatioCheckBox = uicheckbox(app.OptDefPanel, 'Text', '重合度', 'Position', [25 165 100 22]);
      app.MeshingStiffnessCheckBox = uicheckbox(app.OptDefPanel, 'Text', '啮合刚度', 'Position', [25 140 100 22]);
      
      % --- CENTER PANEL (Parameters) ---
      app.ParamRangePanel = uipanel(app.MainGridLayout);
      app.ParamRangePanel.Layout.Row = 2;
      app.ParamRangePanel.Layout.Column = 2;
      app.ParamRangePanel.BorderType = 'none';
      
      y_pos = 300;
      uilabel(app.ParamRangePanel, 'Text', '法向模数:', 'Position', [10 y_pos 100 22]);
      app.NormalModulusEditField = uieditfield(app.ParamRangePanel, 'numeric', 'Position', [120 y_pos 100 22], 'Value', 6);
      
      y_pos = y_pos - 35;
      uilabel(app.ParamRangePanel, 'Text', '小齿轮齿数:', 'Position', [10 y_pos 100 22]);
      app.PinionTeethNumEditField = uieditfield(app.ParamRangePanel, 'numeric', 'Position', [120 y_pos 100 22], 'Value', 32);
      
      
      y_pos = y_pos - 35;
      uilabel(app.ParamRangePanel, 'Text', '齿宽:', 'Position', [10 y_pos 100 22]);
      app.FaceWidthEditField = uieditfield(app.ParamRangePanel, 'numeric', 'Position', [120 y_pos 100 22], 'Value', 20);
      
      y_pos = y_pos - 35;
      uilabel(app.ParamRangePanel, 'Text', '螺旋角:', 'Position', [10 y_pos 100 22]);
      app.HelixAngleEditField = uieditfield(app.ParamRangePanel, 'numeric', 'Position', [120 y_pos 100 22], 'Value', 20);
      
      y_pos = y_pos - 50;
      uilabel(app.ParamRangePanel, 'Text', '预测方法', 'Position', [10 y_pos 80 22]);
      app.PredictionMethodDropDown = uidropdown(app.ParamRangePanel, 'Items', {'BPNN', 'DBPNN', 'GBDT'}, 'Position', [120 y_pos 100 22]);
      
      y_pos = y_pos - 35;
      uilabel(app.ParamRangePanel, 'Text', '优化算法', 'Position', [10 y_pos 80 22]);
      app.AlgorithmDropDown = uidropdown(app.ParamRangePanel, 'Items', {'NSGA-II', 'MOPSO', 'MOGOA'}, 'Position', [120 y_pos 100 22]);
      
      % --- RIGHT PANEL (Results) ---
      app.ResultsPanel = uipanel(app.MainGridLayout);
      app.ResultsPanel.Layout.Row = 2;
      app.ResultsPanel.Layout.Column = 3;
      app.ResultsPanel.BorderType = 'none';
      
      app.StartOptimizationButton = uibutton(app.MainGridLayout, 'push');
      app.StartOptimizationButton.Layout.Row = 1;
      app.StartOptimizationButton.Layout.Column = 3;
      app.StartOptimizationButton.Text = '开始优化';
      app.StartOptimizationButton.FontSize = 16;
      app.StartOptimizationButton.FontWeight = 'bold';
      app.StartOptimizationButton.ButtonPushedFcn = createCallbackFcn(app, @StartOptimizationButtonPushed, true);
      
      uilabel(app.ResultsPanel, 'Text', '优化结果', 'Position', [10 300 100 22], 'FontSize', 16, 'FontWeight', 'bold');
      
      app.ResultsTextArea = uitextarea(app.ResultsPanel);
      app.ResultsTextArea.Position = [10, 180, 240, 120]; % Adjusted position and height
      app.ResultsTextArea.Editable = 'off';
      app.ResultsTextArea.FontName = 'Courier New';
      
      app.ParetoFrontButton = uibutton(app.ResultsPanel, 'push');
      app.ParetoFrontButton.Position = [150, 140, 100, 25]; % Adjusted position
      app.ParetoFrontButton.Text = 'pareto前沿';
      app.ParetoFrontButton.ButtonPushedFcn = createCallbackFcn(app, @ParetoFrontButtonPushed, true);
      
      % --- CREATE PARETO PLOT FIGURE (HIDDEN) ---
      app.ParetoPlotFigure = uifigure('Visible', 'off');
      app.ParetoPlotFigure.Name = 'Pareto Front Plot';
      app.ParetoPlotFigure.Position = [300 300 650 500]; % Window size for the image
      app.ParetoAxes = uiaxes(app.ParetoPlotFigure);
      app.ParetoAxes.Position = [10 10 630 480]; % Axes fill the figure
      
      % Show the figure
      app.UIFigure.Visible = 'on';
    end
  end
  
  % App creation and deletion
  methods (Access = public)
    function app = OptimizationApp
      createComponents(app)
      registerApp(app, app.UIFigure)
      if nargout == 0
        clear app
      end
    end
    
    function delete(app)
      delete(app.UIFigure)
      delete(app.ParetoPlotFigure)
    end
  end
end

