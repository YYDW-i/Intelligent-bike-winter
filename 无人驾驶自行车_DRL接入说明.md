# 无人驾驶自行车代码加入深度强化学习功能说明

## 1. 改动文件

本次提供两个文件：

1. `bike_drl_agent.py`  
   独立的 DQN 模块，包含：
   - 低维状态输入 Q 网络 `FeatureQNetwork`
   - 经验回放 Replay Buffer
   - Target Network
   - ε-greedy 动作选择
   - checkpoint 保存/加载

2. `第二版_DRL接入版.py`  
   在原 `第二版.py` 基础上接入 DQN 残差控制。该版本默认 **不启用 DRL 控制**，防止未训练模型直接随机控制实车。

## 2. 接入思想

原代码已经完成视觉感知和规则控制：

```text
摄像头图像 → 透视变换/Canny/Hough/滑动窗 → x_error → 规则增益 → x_error1 → 串口发送给下位机
```

新增 DRL 后，控制结构变为：

```text
视觉模块输出特征状态 s_t
        ↓
DQN 输出动作 a_t = { -8, -4, 0, +4, +8 }
        ↓
作为规则控制量 x_error1 的小幅残差修正
        ↓
x_error1 + Δu → 安全限幅/变化率限制 → 串口发送
```

也就是说，这不是直接让 DQN 从零控制自行车，而是采用更安全、更适合课程展示的“规则控制 + DQN 残差修正”结构。

## 3. DQN 状态设计

`drl_extract_state()` 将视觉模块输出组织为 16 维状态向量：

1. 当前横向偏差 `x_error`
2. 上一帧横向偏差 `last_x_error`
3. 偏差变化率 `dx_error`
4. 原规则控制输出 `x_error1`
5. 底部横向距离 `bottom_dis`
6. 左线位置 `leftx_mean`
7. 右线位置 `rightx_mean`
8. 车道宽度 `rightx_mean-leftx_mean`
9. 动态中心线 `dynamic_center_x`
10. 动态偏移量 `dynamic_shift_x`
11. 当前寻线状态 `state`
12. 当前任务阶段 `task`
13. 左线检测标志
14. 右线检测标志
15. 双线检测标志
16. 视觉错误标志

## 4. DQN 动作设计

动作不是“左转/右转”这种粗动作，而是对原始规则控制量的残差修正：

```python
action_deltas = (-8, -4, 0, 4, 8)
```

这样设计的好处是：

- 保留原视觉循迹控制的稳定性；
- DQN 只学习微调策略，更容易训练；
- 即使模型输出异常，也会被后续限幅与变化率限制保护。

## 5. 奖励函数设计

`drl_compute_reward()` 当前采用启发式奖励：

```text
奖励 = 居中行驶奖励
     - 横向偏差惩罚
     - 偏差抖动惩罚
     - 大动作惩罚
     - 视觉丢线惩罚
```

目标是让智能体学会：

- 让车辆尽量靠近车道中心；
- 控制动作尽量平滑；
- 减少视觉丢线和大幅转向；
- 在障碍物或弯道状态下给出更合理的小幅修正。

## 6. 如何启用

默认配置：

```python
self.drl_enabled = False
self.drl_train_online = False
self.drl_explore_on_real = False
```

建议流程：

### 第一步：只跑原始视觉控制

保持 `self.drl_enabled = False`，验证原始代码仍正常运行。

### 第二步：采集数据或在仿真中训练

不要一开始就在实车上随机探索。建议先记录：

```text
state, rule_control, actual_control, next_state, reward, done
```

然后离线训练 `bike_drl_agent.py` 中的 DQN。

### 第三步：加载训练好的模型，只做推理

将模型保存为：

```text
pretrained_model/bike_feature_dqn.pth
```

再在 `第二版_DRL接入版.py` 中打开：

```python
self.drl_enabled = True
self.drl_train_online = False
self.drl_explore_on_real = False
```

此时 DQN 只做残差控制，不进行随机探索。

## 7. PPT讲解建议

推荐将无人驾驶自行车 DRL 部分分成 4 页：

### 第1页：从视觉控制到强化学习闭环

图示：

```text
摄像头 → 视觉算法 → 状态 s_t → DQN策略 → 控制动作 a_t → 自行车运动 → 新图像/奖励
```

讲解重点：原项目原本是视觉工程，加入DRL后变成“智能体—环境”闭环系统。

### 第2页：状态空间设计

图示：原始图像旁边列出状态向量。

```text
s_t = [x_error, dx_error, lane_width, dynamic_center_x, obstacle_flag, task_state, ...]
```

讲解重点：不是简单把图片扔给网络，而是利用已有视觉模块提取高质量状态，降低训练难度。

### 第3页：动作与奖励函数

图示：

```text
DQN动作：{-8, -4, 0, +4, +8}
规则控制量：u_rule
最终控制量：u = u_rule + Δu_DQN
```

奖励函数写成：

```text
R = 居中行驶奖励 - 偏离惩罚 - 抖动惩罚 - 大动作惩罚 - 丢线惩罚
```

讲解重点：DQN不是完全替代规则控制，而是学习规则控制的残差修正，安全性和可解释性更好。

### 第4页：DQN训练与部署流程

图示：

```text
离线/仿真训练 → Replay Buffer → Online Q Network → Target Q Network → 保存模型 → 实车推理
```

讲解重点：Target Network和Replay Buffer继承自前面Flappy Bird DQN实验；真实系统部署时关闭随机探索，仅加载训练好的策略。

## 8. 汇报时可以这样说

> 当前自行车项目原始代码主要完成了视觉感知与规则控制。为了将其提升为深度强化学习框架，我没有直接让神经网络端到端控制自行车，而是采用“视觉状态提取 + DQN残差控制”的方式。视觉模块负责把图像转化为可学习状态，DQN负责在规则控制量基础上给出小幅修正动作。这样既保留了原系统的稳定性，又具备通过经验回放和奖励函数不断优化控制策略的可能性。

