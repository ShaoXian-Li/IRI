[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

# IRI — 基于图神经网络的脑动力学建模

把大脑看成一张图：360 个 Glasser 脑区为节点，DTI 结构连接为边。用一个消息传递网络
（message passing graph network）学习节点状态（BOLD 信号）的瞬时变化率，训练完成后
网络本身就是一个可逐步推进的动力学模型；同时可以把每条连接上传递的 message 取出来，
用于研究脑区间通信的强度、排序、梯度与影响力。

## 论文

*A brain dynamic model based on graph neural network reflects the inter-region interactions of cortical areas*

Neurocomputing，DOI：[10.1016/j.neucom.2026.134659](https://doi.org/10.1016/j.neucom.2026.134659)

## 方法要点

| 环节 | 做法 |
| --- | --- |
| 节点特征 | 归一化后的 BOLD 时序片段，`dim = 10`（即一次输入 10 个时间点） |
| 边 | DTI 结构连接矩阵，可用 `Matrix_Length` 或 `Matrix_FNum`，按全局权重 `G` 缩放 |
| 消息生成 | 节点对特征拼接后过 `msg_fnc` 得到边消息，维数 `msg_dim = 30`，再乘边权重 |
| 节点更新 | 自身状态与聚合后的消息拼接，过 `node_fnc` 输出 `dx/dt` |
| 损失 | L1 损失拟合 `dx/dt`，并对边消息加 L1 正则（`test = '_l1_'`） |
| 优化 | Adam（`lr=1e-4`, `weight_decay=1e-8`）+ OneCycleLR，按验证损失保存最优模型 |
| 评估 | 分段预测与连续滚动预测，R² / MAE / MSE、功能连接矩阵、逐脑区 MAE |

模型本身是 [models.py](model/models.py) 里的 `GN` / `OGN`：`GN` 是标准的消息传递层，
`OGN` 在它基础上加入 `dt`、边索引等状态，用 `just_derivative()` 把一次前向当作一个
动力学导数，从而可以像 ODE 一样按时间步进。

## 目录结构

```
.
├── README.md
├── requirements.txt
├── model/
│   ├── README.md
│   ├── models.py          # GN / OGN 消息传递网络
│   └── utils.py           # 全局参数、数据读取、损失、指标、ODE 接口
├── training/
│   ├── README.md
│   └── train.py           # 训练入口
├── testing/
│   ├── README.md
│   ├── test.py            # 预测 + R²/MAE/MSE + 功能连接
│   └── test_saveas_mat.py # 滚动预测并把预测/FC/R² 导出为 .mat
└── scripts/
    ├── README.md
    ├── get_msg.py                 # 逐时刻提取每条连接上的 message
    ├── get_msg_std.py             # 汇总边特征与 message，导出 DataFrame
    ├── get_gradient_receive_msg.py# 节点更新函数对接收消息的雅可比、接收消息总量
    └── get_edge_influence.py      # 逐边剔除，衡量单条连接对预测的影响
```

## 环境与安装

```bash
pip install -r requirements.txt
```

主要依赖：`torch`、`torch-geometric`、`numpy`、`scipy`、`scikit-learn`、`pandas`、`tqdm`。
代码按单卡 GPU 编写（`CUDA_VISIBLE_DEVICES` 在脚本开头写死），CPU 跑不动。

## 数据约定

仓库不附带数据，按下面的结构准备（键名与文件名与代码一一对应）：

```
<DATA_ROOT>/
├── input/<subj>_360_fmri.mat        # 训练输入，键 data，形状 [360, 10, T]
├── msg_input/<subj>_360_fmri.mat    # message 分析用输入，格式同上
├── label/<subj>_360_fmri.mat        # 训练目标，格式同上
├── DTI_edge/<subj>_dti_edge.mat     # 结构连接，键 Matrix_Length / Matrix_FNum
└── results/                         # 所有输出（脚本会自动建子目录）
    ├── models/            # 最优模型权重
    ├── loss/              # 训练曲线数据
    ├── msg_std/ msg/ msg_sortID/ msg_forSR/
    ├── pred_data/ continue_pred_data/ pred_FC/ rigion_MAE/
    ├── pred_data_mat/ pred_FC_mat/ pred_R2_mat/
    └── nodefunc_gradient/ node_receive_msg/ edge_influence/
```

> 注意：路径在代码里写死为 `/data9/lsx/NGSR/...`（`utils.read_data` 与各脚本的
> `get_data` 内）。换机器运行需要把这几处根路径改成自己的数据目录，本仓库未做参数化
> 改动，以保持与原始实验代码一致。

## 复现流程

1. **配置参数**：`model/utils.py::get_parameter()` 里集中存放节点数、特征维数、
   隐藏层宽度、`msg_dim`、batch、epoch、边类型 `edge_res`、全局权重 `G` 等。
2. **训练**：`python training/train.py`
   训练集内部再切 10% 做验证，验证损失下降时保存模型权重与 loss 曲线到 `results/`。
3. **预测与评估**：`python testing/test.py`
   读取对应 `G` 的模型权重，做分段预测与连续滚动预测，输出预测序列、功能连接矩阵，
   以及逐脑区 MAE；`test_saveas_mat.py` 是只做滚动预测并导出 `.mat` 的版本，方便
   MATLAB 端画图。
4. **消息分析**：按依赖顺序运行 `scripts/` 下的脚本
   `get_msg_std.py` → `get_msg.py`（`get_msg.py` 依赖前者的 message 标准差排序），
   `get_gradient_receive_msg.py`、`get_edge_influence.py` 相互独立。

每个脚本的 `__main__` 里都有一个被试列表与 `G` 的循环，批量跑时按需增删。

## 说明

- 仓库只保留代码，模型权重（`*_models.pkl`）、数据（`*.mat`）与结果（`results/`）都没有上传，
  按上面的数据结构自行准备即可复现。
- 原始实验代码中注释掉的备选分支（`_kl_` 损失、节点特征拼接等）原样保留，便于追溯。
