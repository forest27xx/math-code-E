"""
read_mat.py
小工具：检测并读取 .mat 文件（尝试 scipy.loadmat 或 h5py），并打印变量键、类型、shape。
用法：在命令行运行或作为模块导入调用 detect_and_load(path)
"""
import os
import pprint


def is_hdf5(path):
    try:
        import h5py
    except Exception:
        return False
    try:
        return h5py.is_hdf5(path)
    except Exception:
        return False


def _todict(matobj):
    # 递归将 scipy.io.matlab.mio5_params.mat_struct 转为 dict
    try:
        from scipy.io.matlab.mio5_params import mat_struct
    except Exception:
        mat_struct = None

    if mat_struct is None:
        return matobj

    if isinstance(matobj, mat_struct):
        result = {}
        for attr in matobj._fieldnames:
            value = getattr(matobj, attr)
            result[attr] = _todict(value)
        return result
    elif isinstance(matobj, (list, tuple)):
        return [_todict(x) for x in matobj]
    else:
        return matobj


def detect_and_load(path):
    """尝试加载 .mat 文件并返回 dict（或抛出清晰异常）。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"文件不存在: {path}")

    # 优先检查 HDF5 (MAT v7.3)
    if is_hdf5(path):
        try:
            import h5py
        except Exception as e:
            raise RuntimeError(
                "文件为 v7.3(HDF5) 格式，但未安装 h5py: pip install h5py") from e
        with h5py.File(path, 'r') as f:
            keys = list(f.keys())
            info = {k: {'dtype': str(f[k].dtype) if hasattr(f[k], 'dtype') else None,
                        'shape': getattr(f[k], 'shape', None)} for k in keys}
            return {'__format__': 'v7.3-hdf5', '__keys__': keys, '__info__': info, '__raw__': f}

    # 否则尝试使用 scipy.loadmat（适用于 v7 及以前）
    try:
        from scipy import io
    except Exception as e:
        raise RuntimeError("未安装 scipy，请运行: pip install scipy") from e

    mat = io.loadmat(path, struct_as_record=False, squeeze_me=True)

    # 处理 mat_struct
    processed = {}
    for k, v in mat.items():
        if k.startswith('__'):
            processed[k] = v
            continue
        try:
            processed[k] = _todict(v)
        except Exception:
            processed[k] = v

    # 构造简单摘要
    summary = {}
    for k, v in processed.items():
        try:
            import numpy as _np
            if isinstance(v, _np.ndarray):
                summary[k] = ('ndarray', v.shape, str(v.dtype))
            else:
                summary[k] = (type(v).__name__, None)
        except Exception:
            summary[k] = (type(v).__name__, None)

    return {'__format__': 'v7-or-earlier', '__keys__': list(processed.keys()), '__summary__': summary, '__data__': processed}


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print('用法: python read_mat.py PATH_TO_MAT')
        sys.exit(1)
    p = sys.argv[1]
    try:
        out = detect_and_load(p)
        pprint.pprint({k: out[k] for k in (
            '__format__', '__keys__', '__summary__') if k in out}, width=120)
    except Exception as e:
        print('读取失败:', repr(e))
        raise
