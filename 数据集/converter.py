import scipy.io
import pandas as pd
import numpy as np

def convert_mat_to_csv(mat_file_path, csv_file_path):
    """
    将包含多个数组变量的 .mat 文件转换为 .csv 文件。

    参数:
    mat_file_path (str): 输入的 .mat 文件的路径。
    csv_file_path (str): 输出的 .csv 文件的路径。
    """
    try:
        # 1. 使用 scipy 加载 .mat 文件
        mat_data = scipy.io.loadmat(mat_file_path)

        print("文件加载成功。检测到的变量如下：")
        # data.keys() 会返回文件中所有的变量名，包括'__header__', '__version__', '__globals__'
        # 我们需要过滤掉这些非数据变量
        variable_names = [key for key in mat_data.keys() if not key.startswith('__')]
        
        if not variable_names:
            print("错误：在文件中未找到任何数据变量。")
            return

        print(f"找到 {len(variable_names)} 个数据变量: {variable_names}")

        # 2. 创建一个字典来存储将要写入CSV的数据
        data_for_csv = {}

        # 3. 提取每个变量的数据
        # .mat 文件中的数组经常是二维的(例如 shape 为 (1, 1000))
        # 使用 .flatten() 或 [0] 可以将其转换为一维数组，方便存入DataFrame
        for var in variable_names:
            # 确保数据是Numpy数组并将其展平为一维
            data_array = np.array(mat_data[var]).flatten()
            data_for_csv[var] = data_array
            print(f"处理变量 '{var}'，包含 {len(data_array)} 个数据点。")


        # 4. 使用 pandas 创建 DataFrame
        df = pd.DataFrame(data_for_csv)

        # 5. 将 DataFrame 保存为 CSV 文件
        # index=False 表示在CSV文件中不包含行索引号
        df.to_csv(csv_file_path, index=False, encoding='utf-8')

        print(f"\n转换成功！文件已保存为: {csv_file_path}")
        print("\nCSV文件内容预览:")
        print(df.head()) # 显示前5行数据

    except FileNotFoundError:
        print(f"错误：文件 '{mat_file_path}' 未找到。请确保文件路径正确。")
    except Exception as e:
        print(f"处理过程中发生错误: {e}")

# --- 主程序 ---
# 定义输入和输出文件名
mat_filename = 'B007_0.mat'
csv_filename = 'B007_0_converted.csv'

# 调用转换函数
convert_mat_to_csv(mat_filename, csv_filename)