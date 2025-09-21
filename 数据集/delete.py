from pathlib import Path
from send2trash import send2trash

root = Path(r'E:\Forest\Desktop\数学建模E题\数据集')
files = list(root.rglob('*.mat'))  # 搜索子目录
for f in files:
    print('move to recycle bin:', f)
    send2trash(str(f))
print('done. moved', len(files), 'files')
