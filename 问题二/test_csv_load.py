import pandas as pd
import os

# 测试CSV文件加载
def test_csv_loading():
    # 方法1：相对路径
    try:
        csv_path1 = r'Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv'
        df1 = pd.read_csv(csv_path1)
        print(f"方法1成功：{csv_path1}")
        print(f"数据形状：{df1.shape}")
        return True
    except Exception as e:
        print(f"方法1失败：{e}")

    # 方法2：绝对路径
    try:
        csv_path2 = os.path.join(os.getcwd(), 'Q1_VMD分析方法', 'results_vmd_kpca', 'bearing_features.csv')
        df2 = pd.read_csv(csv_path2)
        print(f"方法2成功：{csv_path2}")
        print(f"数据形状：{df2.shape}")
        return True
    except Exception as e:
        print(f"方法2失败：{e}")

    # 方法3：完整路径
    try:
        csv_path3 = r'E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv'
        df3 = pd.read_csv(csv_path3)
        print(f"方法3成功：{csv_path3}")
        print(f"数据形状：{df3.shape}")
        print(f"列名前5个：{list(df3.columns[:5])}")
        print(f"标签列：{df3['label'].value_counts()}")
        return True
    except Exception as e:
        print(f"方法3失败：{e}")

    return False

if __name__ == "__main__":
    print("当前工作目录：", os.getcwd())
    test_csv_loading()