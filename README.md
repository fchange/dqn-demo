# Snake + DQN (PyTorch)

一个从零实现的最小可运行强化学习项目：使用 **DQN** 训练智能体玩贪吃蛇。

- 自定义环境（不依赖 gym）
- 离散动作空间：上 / 下 / 左 / 右
- 状态特征：全局棋盘编码（蛇头 / 蛇身 / 食物）
- 经验回放（Replay Buffer）
- epsilon-greedy 策略
- 目标网络（Target Network）
- 模型保存与加载
- 终端文本可视化（`play` 模式）

## 目录结构

```text
.
├── snake_dqn.py
├── requirements.txt
├── LICENSE
└── README.md
```

## 环境与依赖

- Python 3.9+
- CPU 即可运行，Apple Silicon 可使用 `mps`
- 依赖：
  - torch
  - numpy

安装：

```bash
python3 -m pip install -r requirements.txt
```

## 快速开始

### 1) 训练

```bash
python3 snake_dqn.py train --episodes 5000 --grid-size 10 --save-path dqn_snake_global.pt --device mps --buffer-size 50000 --min-buffer-size 1500 --train-freq 4 --epsilon-decay-steps 25000
```

训练日志会周期性输出：

- `eps`：当前探索率
- `score`：当前回合分数（吃到食物数量）
- `avg50`：最近 50 回合平均分
- `best`：历史最好分数

### 2) 可视化评估

```bash
python3 snake_dqn.py play --model-path dqn_snake_global.pt --episodes 3 --grid-size 10 --sleep 0.08
```

说明：

- `play` 默认使用贪心策略（`epsilon=0`）
- 终端会实时打印棋盘（`H`=蛇头，`S`=蛇身，`F`=食物）

## 状态 / 动作 / 奖励设计

- 状态（`3 x grid_size x grid_size`，直接输入 CNN）：
  - 通道 1：蛇头位置
  - 通道 2：蛇身位置（不含蛇头）
  - 通道 3：食物位置
- 动作（4 离散）：`UP` / `DOWN` / `LEFT` / `RIGHT`
- 奖励：
  - 吃到食物：`+1`
  - 死亡：`-1`
  - 每步：`-0.01`（鼓励尽快吃到食物）

## 训练流程（DQN）

1. 初始化在线网络 `q_net` 与目标网络 `target_net`
2. 与环境交互，按 epsilon-greedy 采样动作
3. 将 `(s, a, r, s', done)` 写入 Replay Buffer
4. 从 Buffer 随机采样一个 batch
5. 用 Bellman 目标更新在线网络参数
6. 每隔固定步数同步目标网络参数

## 多久能看到效果

使用全局棋盘编码后，状态维度更高，通常需要更长训练才能看到稳定提升：

- 初期：经常快速死亡
- 中后期：会主动接近食物，平均分逐步上升

建议先跑 `--episodes 5000`，若收敛不明显可提高到 `8000+`。

## 如何判断模型学会了

可以用以下标准：

1. `avg50` 随训练持续上升并趋于稳定
2. `play` 模式下蛇明显减少无意义撞墙
3. 多次评估平均分显著高于随机策略

## 常用参数

- `--episodes`：训练回合数
- `--grid-size`：棋盘大小（越大越难）
- `--save-path`：模型保存路径
- `--device`：`cpu` / `cuda`
- `--sleep`：可视化播放速度（秒）

## 许可证

本项目使用 [MIT License](./LICENSE)。
