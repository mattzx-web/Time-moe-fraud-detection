# TIME-MOE Fraud Detection

基于原始 [TIME-MOE](https://github.com/Time-OMG/Time-MOE) (ICLR'25 Spotlight) 架构的金融欺诈检测模型。

## 项目来源

本项目基于 TIME-MOE 原项目修改，新增了针对 IEEE Fraud Detection 数据集的欺诈检测能力。

**原始 TIME-MOE 项目**: `/Users/matt/Time-MoE/`

## 主要修改

### 1. 模型架构修改

| 文件 | 修改内容 |
|------|----------|
| `train_timemoe_fraud.py` | 基于原版 `time_moe/models/modeling_time_moe.py` 修改，增加分类头 |
| `train_timemoe_patched.py` | 新增 Diversity-Promoting Auxiliary Loss，修复路由器崩溃问题 |

### 2. 关键技术创新

**Diversity-Promoting Auxiliary Loss**:
- 路由熵最大化 (鼓励专家多样性)
- 垄断惩罚 (>70% 激活触发)
- 降低均等负载损失权重

**温度退火策略**:
- Epoch 1-10: T=2.0 (高温探索, Top-2)
- Epoch 11-30: 线性过渡
- Epoch 31+: T=0.5 (低温收敛, Top-1)

## 实验结果

| 指标 | 原始模型 | Diversity Pilot | 改善 |
|------|----------|-----------------|------|
| **KS** | 0.4433 | **0.4439** | +0.0006 |
| **AUC** | 0.7944 | 0.7936 | -0.0008 |
| **路由器状态** | E2=100% (崩溃) | E0=24%, E1=25%, E2=24%, E3=27% (平衡) | ✅ 已修复 |

## 文件结构

```
fraud_detection/
├── train_timemoe_patched.py      # Diversity-Promoting 损失函数版 (主)
├── train_timemoe_fraud.py         # 原始版本
├── train_timemoe_diversity_pilot.py  # 引导实验
├── train_timemoe_prod.py          # 生产环境训练
├── preprocess_ieee.py             # 数据预处理
├── test_timemoe_mps.py            # Mac MPS 本地测试
├── run_full_pipeline.sh            # 完整训练流程
├── metadata_20260611_192756.json  # 数据集元数据
├── 实验报告_中文版.md              # 中文实验报告
├── 模型架构详解.md                # MoE 架构文档
├── EXPERIMENT_REPORT.md           # 英文实验报告
└── IDEA_REPORT.md                 # 研究想法报告
```

## 快速开始

```bash
# 数据预处理
python preprocess_ieee.py \
    --transaction_path /path/to/train_transaction.csv \
    --identity_path /path/to/train_identity.csv \
    --output_dir ./data \
    --seq_len 25

# 训练 (Diversity-Promoting 版本)
python train_timemoe_patched.py \
    --data_dir ./data \
    --output_dir ./outputs/timemoe_fraud \
    --seed 42
```

## 核心成果

1. **路由器崩溃已修复**: Diversity-Promoting 损失成功防止专家垄断
2. **KS 保持**: 达到 0.4439，超过原始 0.4433
3. **训练稳定**: 所有专家均匀接收 Token (~25% each)

## 参考

- TIME-MOE 原项目: `time_moe/models/modeling_time_moe.py`
- IEEE Fraud Detection: https://www.kaggle.com/c/ieee-fraud-detection