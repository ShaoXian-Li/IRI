# model/ — 网络结构与公共工具

模型和所有脚本共用的代码都放在这里，训练、测试、分析脚本通过脚本开头的
`sys.path` 插入语句从这里导入 `models` 与 `utils`，所以不要把这两个文件挪到别处。

## models.py

| 类 | 说明 |
| --- | --- |
| `GN(n_f, msg_dim, ndim, hidden, aggr)` | 单层消息传递网络。`msg_fnc` 由节点对特征 `[x_i, x_j]` 生成边消息（维数 `msg_dim`），消息乘边权重后聚合，`node_fnc` 把节点自身特征与聚合消息拼接后映射到 `ndim` 维输出。 |
| `OGN(n_f, msg_dim, ndim, dt, edge_index, edge_attr, aggr, hidden)` | 继承 `GN`，额外持有 `dt`、固定边索引与边权重。`just_derivative(g)` 做一次前向，把结果当作节点状态的瞬时变化率 `dx/dt`；`loss(g)` 计算 `dx/dt` 的拟合误差。 |

结构细节：

- `msg_fnc`：`Lin(2*n_f→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→msg_dim)`
- `node_fnc`：`Lin(msg_dim+n_f→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→hidden) → ReLU → Lin(hidden→ndim)`
- 聚合方式默认 `add`；`just_derivative` 支持对输入加高斯扰动的数据增强（`augment`）。

## utils.py

| 函数 | 作用 |
| --- | --- |
| `get_parameter()` | 全局实验参数：节点数 360、`dim=10`、`edge_dim=1`、`hidden=300`、`msg_dim=30`、`aggr='add'`、`test='_l1_'`、`edge_res='len'`、`batch=16`、`total_epochs=100`、`model='MP1'`、`nodef='none'`、`G=0.7`、`sigma=0.01`。改实验设置基本只改这里。 |
| `noramlization(data)` | 按最大最小值做归一化。 |
| `noised(data, sigma)` | 逐点加高斯噪声（训练里用 `augment` 代替，默认不走这里）。 |
| `add_nodef(data, myelin)` | 把节律/受体等节点特征拼到节点特征通道上（当前分支未启用）。 |
| `read_data(...)` | 读 DTI 边矩阵与 BOLD 数据，构造 `edge_index`、`edge_attr`，划分 90%/10% 训练与测试，返回训练张量与测试 `DataLoader`。 |
| `new_loss(self, g, batch, n, test, ...)` | Huber 基础损失 + 消息的 L1 / KL 正则，返回 `(base_loss, reg)`。 |
| `huber(truth, pred, delta)` | Huber 损失。 |
| `value(self, g)` | 返回 R²、余弦相似度、L2 距离三个指标。 |
| `odefunc_first(...)` | 把 `just_derivative` 包装成 `scipy.integrate.odeint` 需要的向量场形式（可选分支）。 |

## 依赖

```
torch>=1.10
torch-geometric>=2.0
numpy>=1.21
scipy>=1.7
scikit-learn>=1.0
```

完整依赖见上一级 [requirements.txt](../requirements.txt)。

## 注意

- `read_data` 里的数据根路径写死为 `/data9/lsx/NGSR/`，换环境需修改。
- `new_loss` 中 `_kl_` 分支的上游代码保留了原始写法，默认分支是 `_l1_`。
