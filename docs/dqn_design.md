# DQN 实现与训练

## 实现

`DQNAgent` 使用两层 ReLU MLP、经验回放、目标网络、Huber 损失和 Adam。
默认启用 Double DQN，由在线网络选择下一动作，目标网络计算该动作的价值。
关闭 `double_dqn` 可切换为标准 DQN。探索率按环境步数线性衰减。
目标值为 `r + gamma * (1 - terminated) * V_next`，超时截断继续 bootstrap。

回放缓冲使用固定容量数组和循环写入。保存文件包含网络、优化器、
步数、探索随机数状态和配置。回放数据不保存，加载后需要重新积累样本。
调用方在创建智能体前使用 `seed_everything` 初始化全局随机种子。

## 冒烟运行

在仓库根目录运行以下命令，依赖为 NumPy、PyTorch、Gymnasium、PyYAML 和 pytest。

```bash
python -m pytest -q -m "not slow"
python scripts/train.py --config configs/dqn/cartpole.yaml --seed 0 --steps 200 --output runs/cartpole-smoke
```

输出目录包含配置、训练 CSV、最新评估 JSON、最佳及末次模型。
评估使用独立环境和固定种子，关闭探索。CartPole 冒烟只验证训练链路。

## 赛道接入

环境负责人完成 RaceEnv 后，在 `env.factory` 中填写 `模块:工厂函数`。
工厂签名为 `factory(config, *, evaluation: bool)`，返回符合 Gymnasium
五元组接口的环境。配置中的 `reward` 由训练入口传给工厂。
评估时工厂应关闭势能塑形，使用固定评测赛道与奖励，并在终局 info 中提供
`success`。默认训练评估间隔为 10000 步，每次 20 回合。
最终验收需在标准及预留赛道分别进行至少 100 回合、3 个种子的评测。

可通过 `env.curriculum_factory` 注入课程调度器工厂。工厂接收环境配置，
返回提供 `select(episode, eval_stats)` 和 `update(eval_stats)` 的对象。
训练时通过 reset 的 `options["track_id"]` 切换赛道。
课程晋级依据评估成功率，评估环境应始终覆盖目标赛道。

## 实验记录

E2 和 E3 应使用相同的训练步数、网络、种子 0/1/2 和评测协议，
只改变奖励塑形开关。正式实验需结合评测与绘图模块汇总成功率、
达到 80% 所需回合数及波动。训练入口的单次评估结果不能代替正式验收。

若训练不稳定，先核查观测范围、终止与截断处理及奖励分量，再逐项调整
学习率、训练步数或 Double DQN。当前尚无赛道训练结果可报告。
