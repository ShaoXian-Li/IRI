# testing/ — 预测与评估

两个脚本都读取 `results/models/` 下已经训练好的权重（同名规则
`<subj>_<res>_<model>_<nodef>_G=<G>_models.pkl`），所以必须先跑
[training/train.py](../training/train.py)。

## test.py —— 分段预测 + 连续预测 + 各项指标

```bash
cd IRI
python testing/test.py
```

从测试段（后 10% 数据）开始，用 `OGN.just_derivative()` 输出作为下一段 10 个时间点的状态：

- **连续预测**（`continue_pred_data`）：把上一步的预测值当作下一步输入，滚动 10 次，
  用来考察误差累积。
- **分段预测**（`pred_data`）：每 10 个时间点用真实数据重新初始化，只预测下一段，
  用来考察单步拟合能力。

在此基础上计算：

| 指标 | 做法 |
| --- | --- |
| R² | 每个时间点、每个特征维上，跨 360 个脑区算 `r2_score` |
| MAE | 每个时间点、每个特征维上，逐脑区的绝对误差（360 维列表） |
| MSE | 同上，`mean_squared_error` |
| 功能连接 | 预测序列与真实序列分别对时间求相关，得到 360×360 FC 矩阵，与真实 FC 叠成 `[2, 360, 360]` |

输出目录（`G` 用 `int(10*G)` 命名，例如 `G7`）：

```
results/pred_data/G7/<subj>_pred.mat             # 分段预测
results/continue_pred_data/G7/<subj>_continue_pred.mat
results/pred_FC/G7/<subj>_FC.mat                 # [2, 360, 360]
results/rigion_MAE/G7/<subj>_allMAE.mat          # 逐脑区 MAE
```

R²、MSE 的保存分支在代码里是注释状态，需要时取消注释即可。

## test_saveas_mat.py —— 滚动预测并导出 .mat

```bash
cd IRI
python testing/test_saveas_mat.py
```

只做 20 步滚动预测（不重新初始化），把预测序列、预测/真实 FC 矩阵、R² 一并存成 `.mat`，
方便在 MATLAB 端画图和做后续统计：

```
results/pred_data_mat/G7/<subj>_pred.mat
results/pred_FC_mat/G7/<subj>_FC.mat
results/pred_R2_mat/G7/<subj>_R2.mat
```

## 可调项

- 被试列表与 `G` 循环：各脚本 `__main__`
- 预测步数：`test.py` 的 `times = 10`，`test_saveas_mat.py` 的 `times = 20`
- 起始时刻：`start = int(data.shape[0] * 0.9)`
- GPU 编号：文件开头的 `os.environ["CUDA_VISIBLE_DEVICES"]`

## 依赖

```
torch>=1.10
torch-geometric>=2.0
numpy>=1.21
scipy>=1.7
scikit-learn>=1.0
```

运行时还需要 `model/` 下的 `models.py` 与 `utils.py`（脚本已自动把它加入 `sys.path`）。
