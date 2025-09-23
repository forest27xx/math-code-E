import os


def print_directory_tree(root_dir, prefix=''):
    """
    递归打印目录树状图
    """
    # 获取当前目录下的所有文件和文件夹
    items = os.listdir(root_dir)

    # 过滤掉隐藏文件（以.开头）
    items = [item for item in items if not item.startswith('.')]
    items.sort()

    for i, item in enumerate(items):
        item_path = os.path.join(root_dir, item)
        is_last = i == len(items) - 1

        # 当前项的连接线
        connector = '└── ' if is_last else '├── '
        print(prefix + connector + item)

        # 如果是目录，递归打印
        if os.path.isdir(item_path):
            extension = '    ' if is_last else '│   '
            print_directory_tree(item_path, prefix + extension)


# 使用示例
if __name__ == "__main__":
    directory_path = input("请输入文件夹路径（默认为当前目录）: ") or "F:/25_09_21_huaweibei/源域数据集/"
    # F:\25_09_21_huaweibei\目标域数据集
    print(f"\n目录树: {os.path.abspath(directory_path)}")
    print_directory_tree(directory_path)
