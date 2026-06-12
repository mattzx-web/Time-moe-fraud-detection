#!/usr/bin/env python3
"""
TIME-MOE Mac MPS 小规模验证脚本
用于测试 MoE 模型在 Apple Silicon MPS 上的运行情况

注意：这是验证代码正确性的最小规模测试，不是完整实验
- 使用缩小模型: d_model=64, 2 layers
- 使用小数据子集: 5000 条样本
- 目标: 验证数据加载、模型前向、训练循环可运行
"""

import os
import sys
import json
import time
import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ============================================================================
# 配置
# ============================================================================
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# 模型配置 (MPS 友好缩小版)
CONFIG = {
    "d_model": 64,          # 原始 256 -> MPS 缩小为 64
    "n_heads": 4,            # 原始 8 -> 缩小为 4
    "n_layers": 2,           # 原始 6 -> 缩小为 2
    "seq_len": 25,           # 时间步数量
    "n_features": 32,        # 输入特征维度 (从 IEEE 提取)
    "n_experts": 5,          # 原始 5 (1 shared + 4 isolated)
    "top_k": 1,              # Top-1 路由
    "d_ff": 128,             # FFN 隐藏层维度
    "dropout": 0.1,
}

# 训练配置
TRAIN_CONFIG = {
    "batch_size": 16,        # MPS 友好的小 batch
    "learning_rate": 1e-3,
    "epochs": 5,             # 少量 epoch 用于验证
    "gradient_clip": 1.0,
    "log_interval": 10,
}

# ============================================================================
# 数据加载与预处理
# ============================================================================
def load_ieee_data(data_path, n_samples=5000, seed=42):
    """加载 IEEE 数据集并提取特征"""
    print(f"加载数据子集: {n_samples} 条...")

    # 加载交易数据
    df = pd.read_csv(data_path)

    # 采样 (保持 fraud 比例)
    fraud_ratio = df['isFraud'].mean()
    fraud_df = df[df['isFraud'] == 1]
    normal_df = df[df['isFraud'] == 0]

    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud

    sampled_fraud = fraud_df.sample(n=min(n_fraud, len(fraud_df)), random_state=seed)
    sampled_normal = normal_df.sample(n=min(n_normal, len(normal_df)), random_state=seed)

    df_sampled = pd.concat([sampled_fraud, sampled_normal]).sample(frac=1, random_state=seed).reset_index(drop=True)

    print(f"采样完成: {len(df_sampled)} 条, 欺诈率: {df_sampled['isFraud'].mean():.4f}")

    return df_sampled

def extract_features(df, seq_len=25):
    """从 IEEE 数据提取时序特征"""
    print("提取特征...")

    # 基础数值特征
    num_cols = ['TransactionAmt', 'card1', 'card2', 'addr1', 'addr2']
    for col in num_cols:
        if col not in df.columns:
            df[col] = 0

    # 时间特征
    df['TransactionDT'] = df['TransactionDT'] - df['TransactionDT'].min()
    df['hour'] = (df['TransactionDT'] / 3600) % 24
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day'] = (df['TransactionDT'] / 86400) % 7
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 7)

    # 金额特征
    df['amt_log'] = np.log1p(df['TransactionAmt'])
    df['amt_zscore'] = (df['TransactionAmt'] - df['TransactionAmt'].mean()) / (df['TransactionAmt'].std() + 1e-10)

    # V 特征 (取前30列)
    v_cols = [f'V{i}' for i in range(1, 31) if f'V{i}' in df.columns]
    for col in v_cols:
        df[col] = df[col].fillna(0)

    # 特征列
    feature_cols = [
        'TransactionAmt', 'amt_log', 'amt_zscore',
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos',
        'card1', 'card2', 'addr1', 'addr2'
    ] + v_cols

    # 确保所有特征存在
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0

    # 填充 NaN
    df[feature_cols] = df[feature_cols].fillna(0)

    # 提取特征矩阵
    features = df[feature_cols].values.astype(np.float32)

    # 标准化
    mean = features.mean(axis=0)
    std = features.std(axis=0) + 1e-10
    features = (features - mean) / std

    print(f"特征维度: {features.shape[1]}")

    return features, df['isFraud'].values, feature_cols

class FraudDataset(Dataset):
    """欺诈检测数据集"""
    def __init__(self, features, labels, seq_len=25):
        self.features = features
        self.labels = labels
        self.seq_len = seq_len

    def __len__(self):
        # 创建滑动窗口样本
        n = len(self.features)
        return max(0, n - self.seq_len)

    def __getitem__(self, idx):
        # 滑动窗口
        start = idx
        end = idx + self.seq_len

        X = torch.tensor(self.features[start:end], dtype=torch.float32)
        y = torch.tensor(self.labels[end - 1], dtype=torch.float32)  # 最后一个时间步的标签

        return X, y

# ============================================================================
# MoE 模型实现 (简化版用于 MPS 验证)
# ============================================================================
class SharedExpert(nn.Module):
    """共享专家 - 始终激活"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))

class IsolatedExpert(nn.Module):
    """独立专家 - 通过路由激活"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))

class MoELayer(nn.Module):
    """MoE 层 - 共享专家 + 独立专家"""
    def __init__(self, d_model, d_ff, n_experts=5, top_k=1):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.d_model = d_model

        # 共享专家 (始终激活)
        self.shared_expert = SharedExpert(d_model, d_ff)

        # 独立专家
        self.experts = nn.ModuleList([
            IsolatedExpert(d_model, d_ff) for _ in range(n_experts - 1)
        ])

        # 路由网络
        self.router = nn.Linear(d_model, n_experts - 1, bias=False)

    def forward(self, x):
        """
        x: [batch, seq_len, d_model]
        """
        batch_size, seq_len, d_model = x.shape

        # 展平以进行路由计算
        x_flat = x.view(-1, d_model)  # [batch*seq_len, d_model]

        # 路由 logits
        router_logits = self.router(x_flat)  # [batch*seq_len, n_experts-1]
        router_probs = torch.softmax(router_logits, dim=-1)

        # Top-k 选择
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-10)

        # 共享专家输出 (始终参与)
        shared_out = self.shared_expert(x_flat)  # [batch*seq_len, d_model]

        # 独立专家输出
        expert_outputs = [expert(x_flat) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [batch*seq_len, n_experts-1, d_model]

        # 根据路由选择加权
        isolated_out = torch.zeros_like(shared_out)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]  # [batch*seq_len]
            prob = top_k_probs[:, k]   # [batch*seq_len]

            # 为每个样本选择对应专家的输出
            for i in range(batch_size * seq_len):
                expert_idx = idx[i].item()
                isolated_out[i] += expert_outputs[i, expert_idx] * prob[i]

        # 组合输出
        output = 0.5 * shared_out + 0.5 * isolated_out

        return output.view(batch_size, seq_len, d_model)

class TimeMoEFraud(nn.Module):
    """TIME-MOE 欺诈检测模型 (MPS 验证版)"""
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 特征嵌入
        self.embedding = nn.Linear(config['n_features'], config['d_model'])

        # Transformer 编码器层
        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=config['d_model'],
                nhead=config['n_heads'],
                dim_feedforward=config['d_ff'],
                dropout=config['dropout'],
                batch_first=True,
                activation='gelu'
            ) for _ in range(config['n_layers'])
        ])

        # MoE 层
        self.moe_layer = MoELayer(
            d_model=config['d_model'],
            d_ff=config['d_ff'],
            n_experts=config['n_experts'],
            top_k=config['top_k']
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'] // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        x: [batch, seq_len, n_features]
        """
        # 嵌入
        x = self.embedding(x)  # [batch, seq_len, d_model]

        # Transformer 编码器
        for layer in self.encoder_layers:
            x = layer(x)

        # MoE 层
        x = self.moe_layer(x)

        # 取最后一个时间步
        x = x[:, -1, :]  # [batch, d_model]

        # 分类
        output = self.classifier(x)  # [batch, 1]

        return output.squeeze(-1)

# ============================================================================
# 训练与评估
# ============================================================================
def train_epoch(model, dataloader, optimizer, criterion, device, config):
    model.train()
    total_loss = 0
    n_samples = 0

    for batch_idx, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        pred = model(X)
        loss = criterion(pred, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
        optimizer.step()

        total_loss += loss.item() * len(y)
        n_samples += len(y)

        if batch_idx % config['log_interval'] == 0:
            print(f"  Batch {batch_idx}: loss={loss.item():.4f}")

    return total_loss / n_samples

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    n_samples = 0
    correct = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            pred = model(X)
            loss = criterion(pred, y)

            total_loss += loss.item() * len(y)
            n_samples += len(y)
            correct += ((pred > 0.5) == y).sum().item()

    return total_loss / n_samples, correct / n_samples

def main():
    parser = argparse.ArgumentParser(description='TIME-MOE Mac MPS 验证')
    parser.add_argument('--data_path', type=str,
                        default='/Users/matt/ieee-fraud-detection/train_transaction.csv',
                        help='IEEE 数据路径')
    parser.add_argument('--n_samples', type=int, default=5000,
                        help='采样数量')
    parser.add_argument('--output_dir', type=str,
                        default='/Users/matt/Exp/outputs/timemoe_mps_test',
                        help='输出目录')
    args = parser.parse_args()

    print("=" * 60)
    print("TIME-MOE Mac MPS 验证")
    print("=" * 60)
    print(f"配置: {json.dumps(CONFIG, indent=2)}")
    print(f"训练: {json.dumps(TRAIN_CONFIG, indent=2)}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. 加载数据
    df = load_ieee_data(args.data_path, n_samples=args.n_samples)

    # 2. 提取特征
    features, labels, feature_names = extract_features(df, seq_len=CONFIG['seq_len'])
    CONFIG['n_features'] = features.shape[1]

    print(f"特征矩阵: {features.shape}")
    print(f"标签分布: 0={np.sum(labels==0)}, 1={np.sum(labels==1)}")

    # 3. 划分训练/测试
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42, stratify=labels
    )

    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # 4. 创建数据集
    train_dataset = FraudDataset(X_train, y_train, seq_len=CONFIG['seq_len'])
    test_dataset = FraudDataset(X_test, y_test, seq_len=CONFIG['seq_len'])

    train_loader = DataLoader(train_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=False)

    print(f"训练批次数: {len(train_loader)}, 测试批次数: {len(test_loader)}")

    # 5. 创建模型
    print("\n初始化模型...")
    model = TimeMoEFraud(CONFIG).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}, 可训练: {trainable_params:,}")

    # 6. 训练
    print("\n开始训练...")
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN_CONFIG['learning_rate'])
    criterion = nn.BCELoss()

    results = {
        'config': CONFIG,
        'train_config': TRAIN_CONFIG,
        'train_loss': [],
        'test_loss': [],
        'test_accuracy': []
    }

    for epoch in range(TRAIN_CONFIG['epochs']):
        epoch_start = time.time()

        train_loss = train_epoch(model, train_loader, optimizer, criterion, DEVICE, TRAIN_CONFIG)
        test_loss, test_acc = evaluate(model, test_loader, criterion, DEVICE)

        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
              f"train_loss={train_loss:.4f}, test_loss={test_loss:.4f}, "
              f"test_acc={test_acc:.4f}, time={epoch_time:.1f}s")

        results['train_loss'].append(train_loss)
        results['test_loss'].append(test_loss)
        results['test_accuracy'].append(test_acc)

    # 7. 保存结果
    output_file = os.path.join(args.output_dir, f'timemoe_mps_results_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n结果已保存: {output_file}")
    print("\n✅ TIME-MOE Mac MPS 验证完成!")
    print("注意: 这是最小规模验证, 结果不代表完整实验效果")

if __name__ == '__main__':
    main()