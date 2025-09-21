# 轴承故障诊断的深度迁移学习

## :book: 1. 简介
本仓库实现了若干常用的基于 PyTorch 的深度迁移学习算法，用于跨载荷（cross-load）故障诊断迁移任务，包含：  

- [x] 常规模拟监督学习分类任务：训练和测试使用相同的机器、工况和故障类型。

- [x] *域适配（domain adaptation）*：源域数据的分布可能与目标域不同，但目标域的标签集合与源域相同，即 $\\mathcal{D} _{s}=(X_s,Y_s)$、$\\mathcal{D} _{t}=(X_t,Y_t)$，$X_s \\ne X_t$，$Y_s = Y_t$。
  - [x] **DDC**：Deep Domain Confusion [[arXiv 2014]](https://arxiv.org/pdf/1412.3474.pdf)
  - [x] **Deep CORAL**：Correlation Alignment for Deep Domain Adaptation [[ECCV 2016]](https://arxiv.org/abs/1607.01719)
  - [x] **DANN**：Unsupervised Domain Adaptation by Backpropagation [[ICML 2015]](http://proceedings.mlr.press/v37/ganin15.pdf)
  - [ ] 待办

- [x] *开放集域适配（Open-set domain adaptation）*：源域数据的分布可能与目标域不同，且目标域的标签集合包含未知类别，即 $\\mathcal{D} _{s}=(X_s,Y_s)$、$\\mathcal{D} _{t}=(X_t,Y_t)$，$X_s \\ne X_t$，$Y_s \\in Y_t$。我们将它们的公共类别 $\\mathcal{Y}_s\\cap \\mathcal{Y}_t$ 称为“已知类别”，将目标域中不在源域内的类别（$\\mathcal{Y}_t\\setminus \\mathcal{Y}_s$）称为“未知类别”。
  - [x] **OSDABP**：Open Set Domain Adaptation by Backpropagation [[ECCV 2018]](http://openaccess.thecvf.com/content_ECCV_2018/papers/Kuniaki_Saito_Adversarial_Open_Set_ECCV_2018_paper.pdf)
  - [ ] 待办

> 有关基于少样本学习的轴承故障诊断方法，请参见：https://github.com/Xiaohan-Chen/few-shot-fault-diagnosis

## :balloon: 2. 引用

关于在轴承故障诊断中应用迁移学习的更多介绍，请参考我们的论文 [paper](https://ieeexplore.ieee.org/document/10042467)。如果您在工作中使用并觉得本仓库有用，请引用我们的论文，感谢：
```
@ARTICLE{10042467,
  author={Chen, Xiaohan and Yang, Rui and Xue, Yihao and Huang, Mengjie and Ferrero, Roberto and Wang, Zidong},
  journal={IEEE Transactions on Instrumentation and Measurement}, 
  title={Deep Transfer Learning for Bearing Fault Diagnosis: A Systematic Review Since 2016}, 
  year={2023},
  volume={72},
  number={},
  pages={1-21},
  doi={10.1109/TIM.2023.3244237}}
```

---
## :wrench: 3. 依赖要求
- python 3.9.12
- Numpy 1.23.1
- pytorch 1.12.0
- scikit-learn 1.1.1
- torchvision 0.13.0

---
## :handbag: 4. 数据集
+从 [CWRU Bearing Dataset Center](https://engineering.case.edu/bearingdatacenter/48k-drive-end-bearing-fault-data) 下载轴承数据集，并将 `.mat` 文件按如下结构放入 `./datasets` 文件夹：
```
datasets/
  └── CWRU/
      ├── Drive_end_0/
      │   └── 97.mat 109.mat 122.mat 135.mat 174.mat 189.mat 201.mat 213.mat 226.mat 238.mat
      ├── Drive_end_1/
      │   └── 98.mat 110.mat 123.mat 136.mat 175.mat 190.mat 202.mat 214.mat 227.mat  239.mat
      ├── Drive_end_2/
      │   └── 99.mat 111.mat 124.mat 137.mat 176.mat 191.mat 203.mat 215.mat 228.mat 240.mat
      └── Drive_end_3/
          └── 100.mat 112.mat 125.mat 138.mat 177.mat 192.mat 204.mat 217.mat 229.mat 241.mat
```

---
## :pencil: 5. 使用方法
> **注意**：在迁移学习任务中，如果要用预训练模型初始化 backbone 和分类器，请先运行常规模型训练任务以生成相应的 checkpoint。

本仓库实现了四种典型的神经网络：MLP、1D CNN、1D ResNet18 以及基于 torchvision 的 2D ResNet18。更多细节见 `./Backbone` 文件夹。

**常规模拟监督学习分类：**
- 在相同机器、工况和故障下训练并测试模型。使用如下命令：
```python
python3 classification.py --datadir './datasets' --max_epoch 100
```

**迁移学习：**
- 使用 DDC 方法时，运行：
```python
python3 DDC.py --datadir './datasets' --backbone "CNN1D" --pretrained False --kernel 'Linear'
```
- 使用 DeepCORAL 方法时，运行：
```python
python3 DDC.py --datadir './datasets' --backbone "CNN1D" --pretrained False --kernel 'CORAL'
```
- 使用 DANN 方法时，运行：
```python
python3 DANN.py --backbone "CNN1D"
```
**开放集域适配（Open Set Domain Adaptation）：**
- 目标域包含未知类别时，运行：
```python
python3 OSDABP.py
```
---
## :flashlight: 6. 结果
> 下面的结果不代表最佳结果。

**常规模拟分类任务：**  
数据集：CWRU  
载荷：3  
标签集： [0,1,2,3,4,5,6,7,8,9]  

|                   | MLPNet | CNN1D | ResNet1D | ResNet2D |
| :---------------: | :----: | :---: | :------: | :------: |
| acc (时域)        | 93.95  | 97.70 |  99.58   |  98.02   |
| acc (频域)        | 99.95  | 99.44 |  100.0   |  99.96   |

**迁移学习：**  
数据集：CWRU  
源载荷：3  
目标载荷：2  
标签集： [0,1,2,3,4,5,6,7,8,9]  
预训练模型：是  

时域：  
|                     | MLPNet | CNN1D | ResNet1D | ResNet2D |
| :-----------------: | :----: | :---: | :------: | :------: |
| DDC (线性核)         | 75.47  | 85.53 |  91.79   |  91.32   |
| DeepCORAL           | 82.33  | 88.23 |  93.88   |  90.84   |
| DANN                | 87.68  | 94.77 |  98.88   |  93.95   |

频域
|           | MLPNet | CNN1D | ResNet1D | ResNet2D |
| :-------: | :----: | :---: | :------: | :------: |
| DeepCORAL | 98.65  | 98.22 |  99.75   |  99.31   |
|   DANN    | 99.38  | 98.74 |  99.89   |  99.47   |

**开放集域适配（Open Set Domain Adaptation）**  
- *OSDABP*
数据集：CWRU  
源载荷：3  
目标载荷：2  
源标签集： [0,1,2,3,4,5]  
目标标签集： [0,1,2,3,4,5,6,7,8,9]  
预训练模型：是  

|  标签    |   0   |   1   |   2   |   3   |   4   |   5   |  unk  | All   | Only known |
| :------: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ----- | ---------- |
|  MLPNet  | 99.83 | 95.96 | 59.76 | 76.10 | 19.85 | 96.58 | 59.21 | 70.21 | 75.99      |
|  CNN1D   | 100.0 | 94.95 | 94.47 | 99.08 | 47.31 | 74.32 | 26.36 | 61.75 | 85.35      |
| ResNet1D | 100.0 | 100.0 | 80.14 | 100.0 | 43.32 | 93.49 | 45.22 | 70.04 | 86.58      |
| ResNet2D | 100.0 | 100.0 | 94.82 | 100.0 | 18.55 | 98.12 | 53.42 | 72.95 | 85.96      |


---
## :camping: 7. 参考
- Multi-scale CNN and LSTM bearing fault diagnosis [[paper](https://link.springer.com/article/10.1007/s10845-020-01600-2)][[GitHub](https://github.com/Xiaohan-Chen/baer_fault_diagnosis)]
- TFPred self-supervised learning for few labeled fault diagnosis [[Paper](https://www.sciencedirect.com/science/article/pii/S0967066124000601)][[GitHub](https://github.com/Xiaohan-Chen/TFPred)]

---
## :globe_with_meridians: 8. 致谢

```
@article{zhao2021applications,
  title={Applications of Unsupervised Deep Transfer Learning to Intelligent Fault Diagnosis: A Survey and Comparative Study},
  author={Zhibin Zhao and Qiyang Zhang and Xiaolei Yu and Chuang Sun and Shibin Wang and Ruqiang Yan and Xuefeng Chen},
  journal={IEEE Transactions on Instrumentation and Measurement},
  year={2021}
}
```

感谢以下贡献者： [@Wang-Dongdong](https://github.com/Wang-Dongdong),[@zhuting233](https://github.com/zhuting233)
