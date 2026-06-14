# Time-MoE Anti-Fraud V2: 全栈升级版反诈模型

## 🎯 核心创新

本版本彻底解决盘古羲和方案在跨时间（OOT）测试时的分布偏移问题，同时融合 Time-MoE 的高效时序动态路由能力。

### 四大核心创新

#### 1. 特征防腐 (Feature Anti-Corrosion)
**问题**: 绝对值特征（金额分桶、数字硬编码）导致 OOT 严重漂移

**解决方案**: 废除离散的 `bucket_amount` 和硬编码的 `is_multi_10000`，改用**局部相对动态统计特征**。

```python
# 金额偏离度: 即使黑产明年更换了全新的绝对金额,
# 但"相对日常行为的异动突兀感"在数学结构上完全同分布
Norm_Amount_t = (Amount_t - μ_28d) / (σ_28d + ε)
```

生成的防腐特征:
- `norm_amount`: 金额偏离度
- `norm_balance`: 余额偏离度
- `freq_deviation`: 交易频次偏离度
- `amount_trend`: 金额趋势
- `amount_accel`: 金额加速度

#### 2. 因果时序差分 Backbone
**问题**: 原 Time-MoE 代码 `torch.diff` 轴污染 + 信号稀释

**解决方案**: 
```python
# 严格在时间轴 (dim=1) 做一阶差分
diff_x = torch.diff(inputs, dim=1)
# 因果守护: 必须在左侧补 0, 确保不泄露未来信息
diff_x = F.pad(diff_x, (0, 0, 1, 0))
```

- 废除 `cls` 和 `mean` 池化
- 改用 `Last-Token` 精确池化（根据 attention_mask 找到真正截断处的最后一笔交易）

#### 3. 混合专家路由 (Hybrid Expert Routing)
**问题**: 极端样本不平衡下，EC 路由将罕见欺诈 Token 丢弃

**解决方案**: 
- **Shared Expert**: 不参与路由，强制经历所有 Token，专门兜底非典型样本
- **Sparse Experts**: Top-K 路由，处理特定风险模式
- **PAD Mask**: 显式将 Padding Token 的权重归零

```python
# Top-2 路由推荐配置
config = {
    'num_experts': 8,   # 8 个稀疏专家
    'top_k': 2,        # Top-2 路由
    'router_temp': 2.0 # 温度 2.0 更平滑
}
```

#### 4. 时间衰减 Focal Loss
**问题**: 一年前的陈旧黑样本拖垮模型对新模式的敏感度

**解决方案**: 指数时间衰减因子

```python
# W_t = exp(-λ · ΔT), 半衰期约 90 天
time_decay = torch.exp(-decay_lambda * time_deltas)

# 组合损失
loss = alpha_t * time_decay * focal_weight * base_loss
```

## 📁 文件结构

```
fraud_detection/
├── train_timemoe_antifraud_v2.py   # 主训练脚本 (V2 全栈升级版)
├── preprocess_antifraud_v2.py       # 防腐特征预处理
├── eval_oot_antifraud.py            # OOT 跨时间评估
└── README_ANTIFRAUD_V2.md           # 本文档
```

## 🚀 快速开始

### 1. 数据预处理（生成防腐特征）

```bash
python fraud_detection/preprocess_antifraud_v2.py \
    --data_dir /path/to/raw/ieee/data \
    --output_dir /path/to/output/antifraud_v2 \
    --seq_len 25 \
    --history_days 28 \
    --test_ratio 0.2
```

### 2. 模型训练

```bash
python fraud_detection/train_timemoe_antifraud_v2.py \
    --data_dir /path/to/output/antifraud_v2 \
    --output_dir /path/to/output/trained_model \
    --num_experts 8 \
    --half_life_days 28 \
    --epochs 100
```

### 3. OOT 评估

```bash
python fraud_detection/eval_oot_antifraud.py \
    --model_path /path/to/output/trained_model/best_model_auc0.95.pt \
    --data_dir /path/to/output/antifraud_v2 \
    --output_dir /path/to/output/oot_evaluation \
    --n_buckets 5
```

## ⚙️ 核心配置

### 模型配置
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `hidden_dim` | 256 | 隐藏层维度 |
| `num_layers` | 6 | Transformer 层数 |
| `num_experts` | 8 | 稀疏专家数量 |
| `top_k` | 2 | Top-K 路由 |
| `router_temp` | 2.0 | 路由器温度 |

### 损失配置
| 参数 | 默认值 | 说明 |
|------|--------|------|
| `focal_gamma` | 2.0 | Focal Loss gamma |
| `decay_lambda` | 0.025 | 时间衰减系数 |
| `half_life_days` | 28 | 半衰期（天） |
| `l_aux_weight` | 0.1 | 路由平衡损失权重 |

## 📊 预期效果

### 对比盘古羲和

| 指标 | 盘古羲和 | Time-MoE V2 |
|------|----------|-------------|
| OOT AUC 衰减 | 显著 | 基本稳定 |
| 特征防腐 | ❌ 绝对值特征 | ✅ 相对动态统计 |
| 时序建模 | 固定窗口 | 因果差分 + Last-Token |
| 专家路由 | N/A | Shared + Sparse 混合 |
| 时间感知 | 无 | 时间衰减 Loss |

### 解决的问题

1. **分布偏移**: 防腐特征使模型对金额通胀、限额调整免疫
2. **信号稀释**: Last-Token 池化确保近期交易不被历史稀释
3. **路由崩塌**: Shared Expert 兜底非典型欺诈样本
4. **模式陈旧**: 时间衰减让模型关注近期新模式

## 🔬 技术验证

### 防腐特征有效性
即使黑产更换作案金额（如从 10000 改为 88888），相对偏离度特征仍能捕获异常，因为用户的日常行为基准也同步变化。

### 因果差分原理
```
原始金额序列: [100, 150, 200, 10000, 12000]
差分序列:     [0, 50, 50, 9800, 2000]
左填充后:     [0, 0, 50, 50, 9800, 2000]

第5个时间步的差分 = 2000 (相对于第4步的突变),
这清晰地标记了异常暴增!
```

### 时间衰减权重
```
样本年龄(天) | 衰减因子 W_t | 权重倍数
------------|------------|----------
0          | 1.000      | 1.0x (最新)
28         | 0.493      | 0.5x
90         | 0.103      | 0.1x
180        | 0.011      | 极低
```

## 📝 注意事项

1. **数据要求**: 需要包含时间戳信息以计算时间衰减
2. **NPU 兼容**: 使用严格的 Left-Padding 和显式 attention_mask，适配昇腾 NPU 静态图
3. **专家数量**: 建议 4-16 个，取决于数据复杂度和计算资源
4. **半衰期**: 根据业务周期调整，建议 28-90 天

## 📚 参考

- 原 Time-MoE 论文
- Switch Transformer (MoE 路由)
- Focal Loss (类别不平衡)
- 时间衰减学习 (Temporal discounting)

---

**版本**: V2.0  
**日期**: 2026-06-13  
**作者**: Time-MoE Team
