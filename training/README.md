# training/ — 训练

## 运行

```bash
cd IRI
python training/train.py
```

脚本会用 `model/utils.py::get_parameter()` 的参数，并从 `model/utils.py::read_data()`
读取数据。

## 训练流程

1. 读入 DTI 边矩阵与 BOLD 数据，归一化后得到 `edge_index`、`edge_attr`、训练张量与测试 `DataLoader`。
2. 用节点特征维数 `n_f` 与边特征维数初始化 `OGN`，搬到 GPU。
3. Adam（`lr=1e-4`，`weight_decay=1e-8`）配合 `OneCycleLR`（`max_lr=1e-4`，`final_div_factor=1e5`）。
4. 每个 epoch：从训练集里随机切 10% 作验证集，重建 `trainloader`/`valloader`，逐 batch 前向、
   反向、更新学习率；损失为 `_l1_` 分支的 `(base_loss + reg) / batch_size`。
5. 记录训练损失、R²、验证损失；验证损失创新低时对测试集评估一次，并用 `state_dict`
   覆盖保存最优模型。
6. 训练结束后把 loss 曲线与最优权重 dump 到 `results/loss/`、`results/models/`。

## 可调项

- 全局参数：`model/utils.py::get_parameter()`
- 被试列表与全局权重 `G` 的循环：`train.py::run()` 的 `for G in [...]`、`for num in [...]`
- GPU 编号：文件开头的 `os.environ["CUDA_VISIBLE_DEVICES"]`

## 输出

```
results/loss/<subj>_<res>_<model>_<nodef>_G=<G>_models_loss.pkl
results/loss/..._R2.pkl
results/loss/..._valloss.pkl
results/loss/..._testloss.pkl
results/models/<subj>_<res>_<model>_<nodef>_G=<G>_models.pkl   # 最优权重
```

## 依赖

```
torch>=1.10
torch-geometric>=2.0
numpy>=1.21
scikit-learn>=1.0
tqdm>=4.62
```

运行时还需要 `model/` 下的 `models.py` 与 `utils.py`（脚本已自动把它加入 `sys.path`）。
