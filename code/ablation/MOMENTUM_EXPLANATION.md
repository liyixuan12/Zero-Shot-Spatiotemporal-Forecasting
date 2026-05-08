# Momentum特征说明文档

## 什么是Momentum？

在本项目中，**Momentum（动量）** 是一个**工程特征**，用于捕捉用户相对于家的位置变化趋势。

## 实现方式

### 计算公式

```python
momentum = distance_2_home.diff()
```

**位置：** `data/internal/data_processing.py` 第361行

### 具体含义

Momentum表示**相邻时间点之间，用户到家距离的变化量**：

- **Momentum > 0**: 用户正在远离家（moving away from home）
- **Momentum < 0**: 用户正在接近家（moving towards home）  
- **Momentum ≈ 0**: 用户距离家的距离基本不变（stationary or moving parallel）

### 计算示例

假设15分钟为一个时间槽：

| 时间 | distance_2_home | momentum |
|------|-----------------|----------|
| 09:00 | 1000米 | NaN（第一个点） |
| 09:15 | 1500米 | +500米（远离家） |
| 09:30 | 2000米 | +500米（继续远离） |
| 09:45 | 1800米 | -200米（开始接近家） |
| 10:00 | 1200米 | -600米（快速接近家） |
| 10:15 | 500米 | -700米（更快接近家） |
| 10:30 | 50米 | -450米（到家附近） |

## 在消融实验中的使用

### 特征配置

Momentum在以下实验中被使用：

- ✅ **Experiment 4**: 首次引入（与distance一起）
- ✅ **Experiment 5**: 保留（测试移除Time2Vec的影响）
- ✅ **Experiment 6**: 保留（测试添加velocity）
- ✅ **Experiment 7**: 保留（测试添加angular）

**不使用Momentum的实验：**
- ❌ **Experiment 0-3**: 这些实验专注于基础特征

### 配置方式

```python
# Experiment 4的配置
"features": {
    "use_gps": True,          # GPS坐标
    "use_distance": True,     # 到家的距离
    "use_momentum": True,     # ← Momentum特征
    "use_temporal": True,     # 时间特征
}
```

## 数据流程

### 1. 生成阶段（data_processing.py）

```python
# 在normalize之前计算
if add_temporal_features == True:
    df["momentum"] = df["distance_2_home"].diff()

# 添加到特征列表
x_traj_list = [
    long,           # 索引 0
    lat,            # 索引 1
    distance_2_home,# 索引 2
    minute,         # 索引 3
    momentum        # 索引 4（如果add_temporal_features=True）
]
```

### 2. 过滤阶段（ablation_data_procurer.py）

```python
# 根据配置选择是否包含momentum
if features_config.get("use_momentum", False) and x_traj.shape[-1] > 4:
    new_x_traj_list.append(x_traj[:, :, 4:5])  # 索引4的momentum特征
```

### 3. 特征维度

当使用momentum时：
- **Exp 4**: x_traj维度 = 4 (long, lat, distance, momentum)
- **Exp 5**: x_traj维度 = 4 (同上)
- **Exp 6**: x_traj维度 = 5 (Exp 4 + velocity)
- **Exp 7**: x_traj维度 = 5 (Exp 4 + angular)

## 与其他特征的关系

### Momentum vs Distance

- **Distance**: 静态位置信息（"用户在哪里"）
- **Momentum**: 动态变化信息（"用户往哪个方向移动"）

### Momentum vs Velocity

- **Momentum**: 距离变化量（米）
  ```python
  momentum = distance[t] - distance[t-1]
  ```

- **Velocity**: 速度（米/秒）
  ```python
  velocity = actual_distance / time_interval
  # 使用球面距离计算GPS点之间的实际移动距离
  ```

**关键区别：**
- Momentum只考虑到家的距离变化（一维）
- Velocity考虑实际移动速度（可能绕圈移动，距离家不变但velocity不为0）

### Momentum vs Angular Change

- **Momentum**: 距离变化的方向（接近/远离）
- **Angular**: 移动方向的变化（转弯的角度）

## 为什么使用Momentum？

### 论文中的动机

根据论文，添加momentum特征的原因：

1. **捕捉移动趋势**: 预测用户是否会回家，不仅要知道当前位置，还要知道移动方向
2. **简单高效**: 相比velocity和angular，momentum计算简单且效果好
3. **实验验证**: Experiment 4（with momentum）相比Experiment 3（without momentum）有显著提升

### 实际意义

**场景1: 预测用户即将到家**
- 当前距离: 1000米
- Momentum: -200米（负值，正在接近）
- → 模型可以推断：用户正在回家的路上

**场景2: 预测用户离开家**
- 当前距离: 100米（在家附近）
- Momentum: +300米（正值，正在远离）
- → 模型可以推断：用户刚离开家

**场景3: 用户静止**
- 当前距离: 5000米
- Momentum: 0米（无变化）
- → 模型可以推断：用户可能在工作场所或其他固定地点

## 注意事项

### 1. 第一个数据点

第一个时间点的momentum值为NaN（因为没有前一个点），需要处理：
```python
df["distance_2_home"] = df["distance_2_home"].ffill()
```

### 2. 归一化

Momentum使用与distance相同的归一化方式（除以25000）：
```python
# distance已经归一化
momentum = distance[t] - distance[t-1]  # 自动继承归一化
```

### 3. 配置关联

在当前实现中，momentum的生成由 `add_temporal_features` 控制：

```python
# ablation_data_procurer.py 第124行
add_temporal_features=features_config.get("use_momentum", False)
```

**注意：** 这个命名有些混淆，因为"temporal"通常指时间特征，但这里实际控制的是momentum。

## 调试和验证

### 查看momentum值

启用调试模式：
```bash
export ABLATION_DEBUG=True
python ablation/test_features.py
```

### 预期输出

对于Experiment 4：
```
[DEBUG] Exp 4 特征维度: x_traj=4, x_additional=10
```

x_traj的4个特征为：
1. long (经度)
2. lat (纬度)
3. distance_2_home (距离)
4. momentum (动量) ← 第4个特征

## 总结

| 特性 | 说明 |
|------|------|
| **类型** | 工程特征（Engineered Feature） |
| **定义** | 相邻时间点距离家的变化量 |
| **计算** | `distance[t] - distance[t-1]` |
| **单位** | 米（归一化后为米/25000） |
| **用途** | 捕捉用户相对于家的移动趋势 |
| **首次引入** | Experiment 4 |
| **特征索引** | x_traj[:, :, 4] |
| **维度贡献** | +1（增加1个特征维度） |

Momentum是一个简单但有效的特征，帮助模型理解用户的移动模式和意图！🎯
