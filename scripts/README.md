# scripts/ — 消息（message）与连接分析

模型把「节点状态」通过边变换后传递，边上的这条向量就是 message。本目录的脚本在训练好的
模型上前向计算，把 message 及其派生量导出来做机制分析。所有脚本都依赖
[training/train.py](../training/train.py) 产出的模型权重。

## 脚本说明

### get_msg_std.py

对 `msg_input/` 里的数据取第 100–149 个时间点，对每条边整理成一行
`[x1(10 维), x2(10 维), attr, msg(30 维)]`，拼成 DataFrame 并额外计算两个节点第一维特征
之差 `dx`，输出 pickle 供后续统计/表征分析使用。

- 输出：`results/msg_forSR/<subj>_msg_info.pkl`
- 代码里还留了一段「按 message 各维度求标准差并保存到 `results/msg_std/`」的注释分支，
  `get_msg.py` 的排序依赖它，需要时取消注释先跑一遍。

### get_msg.py

在 200 个时间点上逐时刻计算每条连接的消息，并按 message 各维标准差降序重排维度
（标准差从 `results/msg_std/` 读取），得到「最活跃的 message 维度排在最前」的张量。

- 输出：`results/msg/<subj>_msg.pkl`（200 × 边数 × 30）、
  `results/msg_sortID/<subj>_msg_sort_id.pkl`（维度排序索引）
- 输入目录用的是 `msg_input/`

### get_gradient_receive_msg.py

对每个时刻、每个节点，把该节点收到的全部消息求和，与节点自身状态拼接后送入 `node_fnc`，
用 `torch.autograd.functional.jacobian` 求输出对消息各维的偏导，刻画节点更新函数
对接收信息的敏感度；同时保存节点接收的消息总量。

- 输出：`results/nodefunc_gradient/<subj>_node_gradient.pkl`（200 × 360 × 10 × 30）、
  `results/node_receive_msg/<subj>_node_receive_msg.pkl`（360 × 30 × 200）
- 计算量最大，节点与时刻都是显式循环

### get_edge_influence.py

先算基线预测 MAE，然后逐条边从 `edge_index` / `edge_attr` 中删掉、重算 MAE，
两者之差即该连接对当前预测的影响力。

- 输出：`results/edge_influence/<subj>_edge_influence.pkl`（边数 × 1）
- 循环次数等于边数，边多时非常耗时，建议先在小规模子图上验证

## 运行顺序

```
get_msg_std.py  ──(msg_std)──>  get_msg.py
get_gradient_receive_msg.py      # 独立
get_edge_influence.py            # 独立
```

```bash
cd IRI
python scripts/get_msg_std.py
python scripts/get_msg.py
python scripts/get_gradient_receive_msg.py
python scripts/get_edge_influence.py
```

## 依赖

```
torch>=1.10
torch-geometric>=2.0
numpy>=1.21
scipy>=1.7
pandas>=1.3
```

运行时还需要 `model/` 下的 `models.py` 与 `utils.py`（脚本已自动把它加入 `sys.path`）。
