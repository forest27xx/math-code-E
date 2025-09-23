import pandas as pd
import numpy as np

# 调试CSV数据
def debug_csv():
    csv_path = r'E:\Forest\Desktop\数学建模E题\Q1_VMD分析方法\results_vmd_kpca\bearing_features.csv'

    try:
        df = pd.read_csv(csv_path, encoding='utf-8-sig')
        print(f"数据形状: {df.shape}")
        print(f"列数: {len(df.columns)}")

        # 检查数据类型
        print("\n数据类型统计:")
        print(df.dtypes.value_counts())

        # 找出非数值列
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        print(f"\n非数值列: {non_numeric_cols}")

        # 检查每个非数值列的内容
        for col in non_numeric_cols:
            print(f"\n列 '{col}' 的唯一值:")
            unique_vals = df[col].unique()
            print(f"唯一值数量: {len(unique_vals)}")
            if len(unique_vals) <= 10:
                print(f"唯一值: {unique_vals}")
            else:
                print(f"前5个值: {unique_vals[:5]}")
                print(f"值长度示例: {[len(str(v)) for v in unique_vals[:3]]}")

        # 检查数值列中是否有字符串
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        print(f"\n数值列数量: {len(numeric_cols)}")

        # 检查是否有隐藏的字符串
        for col in df.columns:
            if col not in non_numeric_cols:
                # 检查是否有非数值
                try:
                    pd.to_numeric(df[col], errors='raise')
                except:
                    print(f"列 '{col}' 包含非数值数据")
                    print(f"样本: {df[col].head()}")
                    print(f"数据类型: {df[col].dtype}")

        return df

    except Exception as e:
        print(f"错误: {e}")
        return None

if __name__ == "__main__":
    debug_csv()