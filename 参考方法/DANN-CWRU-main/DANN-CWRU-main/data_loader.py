from torch.utils.data import Dataset
from PIL import Image
import os
import glob
import numpy as np
from scipy.fftpack import fft, fftshift
from scipy.signal import stft
from torch.utils.data import DataLoader, ConcatDataset
from CWRUDataset import CWRUDataset
import logging

# Configure logging for debugging
logging.basicConfig(level=logging.DEBUG,
                    format='%(asctime)s - %(levelname)s - %(message)s')


def load_data(root_path, src, tar, batch_size):
    A = {'B007': 'dataset/CWRU/12k_Drive_End_B007_0_118.mat',
         'OR021': 'dataset/CWRU/12k_Drive_End_OR021@6_0_234.mat',
         'OR014': 'dataset/CWRU/12k_Drive_End_OR014@6_0_197.mat',
         'B014': 'dataset/CWRU/12k_Drive_End_B014_0_185.mat',
         'IR021': 'dataset/CWRU/12k_Drive_End_IR021_0_209.mat',
         'B021': 'dataset/CWRU/12k_Drive_End_B021_0_222.mat',
         'IR007': 'dataset/CWRU/12k_Drive_End_IR007_0_105.mat',
         'IR014': 'dataset/CWRU/12k_Drive_End_IR014_0_169.mat',
         'OR007': 'dataset/CWRU/12k_Drive_End_OR007@6_0_130.mat'}
    B = {'IR007': 'dataset/CWRU/12k_Drive_End_IR007_1_106.mat',
         'IR014': 'dataset/CWRU/12k_Drive_End_IR014_1_170.mat',
         'B007': 'dataset/CWRU/12k_Drive_End_B007_1_119.mat',
         'B021': 'dataset/CWRU/12k_Drive_End_B021_1_223.mat',
         'OR021': 'dataset/CWRU/12k_Drive_End_OR021@6_1_235.mat',
         'B014': 'dataset/CWRU/12k_Drive_End_B014_1_186.mat',
         'IR021': 'dataset/CWRU/12k_Drive_End_IR021_1_210.mat',
         'OR007': 'dataset/CWRU/12k_Drive_End_OR007@6_1_131.mat',
         'OR014': 'dataset/CWRU/12k_Drive_End_OR014@6_1_198.mat'}
    C = {'OR007': 'dataset/CWRU/12k_Drive_End_OR007@6_2_132.mat',
         'OR021': 'dataset/CWRU/12k_Drive_End_OR021@6_2_236.mat',
         'IR021': 'dataset/CWRU/12k_Drive_End_IR021_2_211.mat',
         'B007': 'dataset/CWRU/12k_Drive_End_B007_2_120.mat',
         'B021': 'dataset/CWRU/12k_Drive_End_B021_2_224.mat',
         'OR014': 'dataset/CWRU/12k_Drive_End_OR014@6_2_199.mat',
         'IR014': 'dataset/CWRU/12k_Drive_End_IR014_2_171.mat',
         'IR007': 'dataset/CWRU/12k_Drive_End_IR007_2_107.mat',
         'B014': 'dataset/CWRU/12k_Drive_End_B014_2_187.mat'}
    D = {'OR021': 'dataset/CWRU/12k_Drive_End_OR021@6_3_237.mat',
         'B014': 'dataset/CWRU/12k_Drive_End_B014_3_188.mat',
         'B007': 'dataset/CWRU/12k_Drive_End_B007_3_121.mat',
         'IR014': 'dataset/CWRU/12k_Drive_End_IR014_3_172.mat',
         'B021': 'dataset/CWRU/12k_Drive_End_B021_3_225.mat',
         'OR014': 'dataset/CWRU/12k_Drive_End_OR014@6_3_200.mat',
         'OR007': 'dataset/CWRU/12k_Drive_End_OR007@6_3_133.mat',
         'IR007': 'dataset/CWRU/12k_Drive_End_IR007_3_108.mat',
         'IR021': 'dataset/CWRU/12k_Drive_End_IR021_3_212.mat'}
    source_A_dataset = CWRUDataset(A)
    target_D_dataset = CWRUDataset(B)
    test_D_dataset = ConcatDataset([CWRUDataset(C), CWRUDataset(D)])
    source = DataLoader(dataset=source_A_dataset,
                        batch_size=batch_size, shuffle=True)
    target = DataLoader(dataset=target_D_dataset,
                        batch_size=batch_size, shuffle=True)
    test = DataLoader(dataset=test_D_dataset,
                      batch_size=batch_size, shuffle=True)
    return source, target, test


class GetLoader(Dataset):
    def __init__(self, data_root, data_list, transform=None):
        self.root = data_root
        self.transform = transform

        f = open(data_list, 'r')
        data_list = f.readlines()
        f.close()

        self.n_data = len(data_list)

        self.img_paths = []
        self.img_labels = []

        for data in data_list:
            self.img_paths.append(data[:-3])
            self.img_labels.append(data[-2])

    def __getitem__(self, item):
        img_paths, labels = self.img_paths[item], self.img_labels[item]
        imgs = Image.open(os.path.join(self.root, img_paths)).convert('RGB')

        if self.transform is not None:
            imgs = self.transform(imgs)
            labels = int(labels)

        return imgs, labels

    def __len__(self):
        return self.n_data


class Get1DLoader(Dataset):
    def __init__(self, globpath, path=None, trans=None):
        if path is not None:
            self.pathlist = path
        else:
            self.pathlist = glob.glob(globpath)
        self.trans = trans
        self.index = 0
        self.datalist = readfile(self.pathlist[self.index])
        self.rawdata = [readfile(i) for i in self.pathlist]

        self.len = 1000 * len(self.pathlist)
        self.randomclass = np.random.randint(0, self.len/1000, self.len)
        self.randomstart = np.random.randint(0, 1000, self.len)

    def __getitem__(self, item):
        # if item % 10 ==0 and item != 0:
        #     self.reload()
        # count = item % 10
        # stop = len(self.datalist) - 20000
        # datarange = np.linspace(0,stop,10,dtype=np.int32)
        # label =  self.pathlist[self.index].split("\\")[-3]
        # label = int(label)
        # pointstart = datarange[count]
        # pointend = datarange[count] + 20000
        # 简单随机化
        randindex = self.randomclass[item]
        rawdata = self.rawdata[randindex]
        randstart = self.randomstart[item]
        stop = len(rawdata) - 20000
        datarange = np.linspace(0, stop, 1000, dtype=np.int32)
        pointstart = datarange[randstart]
        pointend = pointstart + 20000
        label = self.pathlist[randindex].split("/")[-3]
        label = int(label)
        ####

        _, _, data_stft = stft(
            np.array(rawdata[pointstart:pointend]), fs=20000)
        data_stft = np.abs(data_stft)
        data_stft = np.array(data_stft, dtype=np.float32)
        data_stft = data_stft[:128, :128]
        norms = np.linalg.norm(data_stft, axis=1)
        return data_stft/norms, label  # 必须要随机化

    def __len__(self):
        return 1000 * len(self.pathlist)

    def reload(self):
        # print("reload")
        # self.count = 0
        self.index = self.index + 1
        self.datalist = readfile(self.pathlist[self.index])


def readfile(filename):
    dataNum = 0
    max = 0
    dataList = []
    with open(filename, "r") as f:
        for line in f.readlines():
            linestr = line.strip('\n')
            dataList.append(float(linestr))
            dataNum += 1
            if float(linestr) >= max:
                max = float(linestr)
    return dataList


def read_csv(filename):
    """Read a csv file containing numeric time-series data.
    Handles BOM and skips header rows if present.
    """
    logging.debug(f"Attempting to read CSV file: {filename}")
    try:
        with open(filename, 'r', encoding='utf-8-sig') as f:
            data = np.loadtxt(f, delimiter=',', skiprows=1)
        logging.debug(f"Successfully read CSV file with shape: {data.shape}")
    except Exception as e:
        logging.warning(
            f"Failed to read CSV with loadtxt, trying genfromtxt. Error: {e}")
        try:
            with open(filename, 'r', encoding='utf-8-sig') as f:
                data = np.genfromtxt(f, delimiter=',', skip_header=1)
            logging.debug(
                f"Successfully read CSV file with genfromtxt, shape: {data.shape}")
        except Exception as e2:
            logging.error(f"Failed to read CSV file: {filename}. Error: {e2}")
            raise ValueError(f"Unable to read CSV file: {filename}")
    if data.ndim > 1:
        # flatten columns if multiple columns
        data = data.ravel()
        logging.debug(
            f"Flattened CSV data to 1D array with length: {len(data)}")
    return data.astype(np.float32)


class CSV1DLoader(Dataset):
    """Dataset for 1D time-series stored as individual .csv files.

    Assumptions:
    - Each .csv contains a single time-series (one column or multiple columns which will be flattened).
    - Label is inferred from the parent directory name (last folder). If it is numeric it will be cast to int;
      otherwise labels will be mapped to integer indices.
    - segment_length controls how many points are used per sample (default 20000). If a file is shorter, it will be skipped.
    - samples_per_file controls how many windowed samples to take per file (default 1). Windows are evenly spaced.
    """

    def __init__(self, root_dir, recursive=True, segment_length=20000, samples_per_file=1, transform=None):
        logging.debug(f"Initializing CSV1DLoader with root_dir: {root_dir}")
        pattern = os.path.join(
            root_dir, '**', '*.csv') if recursive else os.path.join(root_dir, '*.csv')
        self.files = sorted(glob.glob(pattern, recursive=recursive))
        logging.debug(f"Found {len(self.files)} CSV files.")
        self.segment_length = int(segment_length)
        self.samples_per_file = int(samples_per_file)
        self.transform = transform

        # build label mapping
        labels = []
        for p in self.files:
            parent = os.path.basename(os.path.dirname(p))
            labels.append(parent)
        unique = sorted(list(dict.fromkeys(labels)))
        self.label_map = {k: i for i, k in enumerate(unique)}
        logging.debug(f"Generated label map: {self.label_map}")

        # build index of (file_path, window_index)
        self.index = []
        for fp in self.files:
            data = read_csv(fp)
            L = data.shape[0]
            if L < self.segment_length:
                # skip short files
                logging.warning(
                    f"Skipping file {fp} due to insufficient length: {L}")
                continue
            # compute start positions evenly spaced
            if self.samples_per_file == 1:
                starts = [0]
            else:
                max_start = L - self.segment_length
                starts = list(
                    (np.linspace(0, max_start, self.samples_per_file)).astype(int))
            for s in starts:
                self.index.append((fp, s))
        logging.debug(f"Built index with {len(self.index)} entries.")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        fp, start = self.index[idx]
        label_name = os.path.basename(os.path.dirname(fp))
        label = self.label_map[label_name]
        data = read_csv(fp)
        segment = data[start:start + self.segment_length]
        # compute STFT like Get1DLoader
        _, _, data_stft = stft(np.array(segment), fs=20000)
        data_stft = np.abs(data_stft)
        data_stft = np.array(data_stft, dtype=np.float32)
        # crop/pad to 128x128
        h, w = data_stft.shape
        H = min(128, h)
        W = min(128, w)
        out = np.zeros((128, 128), dtype=np.float32)
        out[:H, :W] = data_stft[:H, :W]
        norms = np.linalg.norm(out, axis=1)
        sample = out / (norms + 1e-8)
        if self.transform is not None:
            sample = self.transform(sample)
        logging.debug(f"Loaded sample with label: {label}")
        return sample, int(label)


def load_csv_data(root_dir, batch_size=32, segment_length=20000, samples_per_file=1, shuffle=True):
    """Create DataLoader for CSV dataset folder.

    Example usage:
        source_loader = load_csv_data(r'E:\...\数据集\csv数据集', batch_size=64)
    """
    dataset = CSV1DLoader(root_dir, recursive=True,
                          segment_length=segment_length, samples_per_file=samples_per_file)
    loader = DataLoader(
        dataset=dataset, batch_size=batch_size, shuffle=shuffle)
    return loader


def spectrum(signal: np.ndarray):
    N = 20000                        # 采样点数
    sample_freq = 20000                 # 采样频率 120 Hz, 大于两倍的最高频率
    sample_interval = 1/sample_freq   # 采样间隔
    signal_len = N*sample_interval    # 信号长度
    t = np.arange(0, signal_len, sample_interval)
    fft_data = fft(signal)
    # 这里幅值要进行一定的处理，才能得到与真实的信号幅值相对应
    fft_amp0 = np.array(np.abs(fft_data)/N*2)   # 用于计算双边谱
    direct = fft_amp0[0]
    fft_amp0[0] = 0
    N_2 = int(N/2)
    fft_amp1 = fft_amp0[0:N_2]  # 单边谱
    # 计算频谱的频率轴
    list1 = np.array(range(0, int(N/2)))
    freq1 = sample_freq*list1/N        # 单边谱的频率轴
    return (fft_amp1, freq1)


def feature_extra(timeDomainData, sampleRate=20000):
    reslut = {}
    N = len(timeDomainData)  # 采样个数
    # 时域特征
    F1 = sum(timeDomainData) / N  # 均值
    F2 = (sum((timeDomainData - F1)**2)/(N-1))**0.5  # 标准差
    # F3与原公式有点不一样，原公式不求绝对值，但是信号有负数
    F3 = (np.sum(np.power(np.abs(timeDomainData), 0.5))/N)**2
    F4 = (np.sum(np.power(timeDomainData, 2))/N)**0.5
    F5 = np.max(np.abs(timeDomainData))  # 最大值
    F6 = np.sum(np.power(timeDomainData-F1, 3)) / \
        ((N-1)*F2**3)  # 偏度系数 可以描述分布的形状特征，刻画分布对称性
    F7 = np.sum((timeDomainData-F1)**4) / \
        ((N-1)*(F2**4))  # 峰度系数，可以描述分布的形状特征，刻画分布的陡峭性
    F8 = F5 / F4
    F9 = F5/F3
    F10 = F4/(1/N*np.sum(np.abs(timeDomainData)))
    F11 = F10/F4 * F5
    # 计算单边谱,因为双边谱完全是对称的
    fft_data = fft(timeDomainData)
    fft_amp = np.array(np.abs(fft_data)/N*2)[0:int(N/2)]  # s(k)
    fft_amp[0] *= 0.5
    # 绘制频率轴
    list = np.array(range(0, int(N/2)))
    freq = sampleRate*list/N  # f(k)
    # 频域特征
    K = list.size  # 谱线数
    F12 = np.sum(fft_amp)/K
    F13 = np.sum((fft_amp-F12)**2)/(K-1)
    F14 = np.sum((fft_amp-F12)**3)/(K*(F13**2))
    F15 = np.sum((fft_amp-F12)**4)/(K*(F13**2))
    F16 = np.sum((fft_amp*freq))/(F12*K)
    F17 = (np.sum((freq - F16)**2 * fft_amp)/K)**0.5
    temp = np.sum(freq**2 * fft_amp)
    F18 = (temp/(F12*K))**0.5
    F19 = (np.sum(freq**4 * fft_amp)/temp)**0.5
    F20 = temp / ((F12*K)**0.5 * F19*temp**0.5)
    F21 = F17 / F16
    F22 = np.sum((freq-F16)**3 * fft_amp)/(K*F17**3)
    F23 = np.sum((freq-F16)**4 * fft_amp)/(K * F17**4)
    # F24 = np.sum((freq - F16)**0.5 * fft_amp)/(K* F17**0.5) #开方也出现错误
    # 简单统计值
    efficient = np.sum(fft_amp)
    rms = np.mean(fft_amp**2)**0.5
    reslut['timeDomain'] = [F1, F2, F3, F4, F5, F6, F7, F8, F9, F10, F11]
    reslut['frequencyDomain'] = [F12, F13, F14,
                                 F15, F16, F17, F18, F19, F20, F21, F22, F23]
    reslut['simple'] = [efficient, rms]
    return reslut
