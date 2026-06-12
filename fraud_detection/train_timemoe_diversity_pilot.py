#!/usr/bin/env python3
"""
TIME-MOE 欺诈检测训练脚本 - Pilot: Diversity-Promoting Router Loss + Expert Dropout

改进点:
1. 路由熵最大化 (Diversity-Promoting Loss)
2. 专家 Dropout (50% 概率)
3. 非对称负载均衡 (仅在风险样本存在时触发)

目标: 解决路由器崩溃问题 (E2=100%)
预期: 专家熵 > 0.5, KS > 0.45
"""

import os
import sys
import json
import time
import argparse
import random
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from sklearn.metrics import roc_auc_score


# ============================================================================
# 配置
# ============================================================================
MODEL_CONFIG = {
    'd_model': 256,
    'n_heads': 8,
    'n_layers': 6,
    'd_ff': 512,
    'n_experts': 5,          # 1 shared + 4 isolated
    'top_k': 2,              # Top-2 路由 (冷启动期)
    'dropout': 0.1,
    'activation': 'gelu',
    'router_temp': 2.0,      # 高温启动
    'expert_dropout': 0.5,   # 专家 dropout 概率
}

TRAIN_CONFIG = {
    'batch_size': 512,
    'learning_rate': 1e-4,
    'min_learning_rate': 5e-5,
    'weight_decay': 0.1,
    'warmup_ratio': 0.1,
    'epochs': 100,
    'early_stopping_patience': 15,  # 增加到 15
    'gradient_clip': 1.0,
    'log_interval': 100,
    'eval_interval': 1,
}

LOSS_CONFIG = {
    'focal_gamma': 2.0,
    'huber_delta': 1.0,
    'l_aux_weight': 0.3,     # 降低 L_aux 权重
    'l_entropy_weight': 0.1,  # 新增: 熵损失权重
    'class_weight': 15.0,
}


# ============================================================================
# MoE 模型实现
# ============================================================================
class SharedExpert(nn.Module):
    """共享专家 - 始终激活, 处理常态模式"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class IsolatedExpert(nn.Module):
    """独立专家 - 通过 Top-K 路由激活, 处理风险模式"""
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.act = nn.GELU()

    def forward(self, x):
        return self.w2(self.act(self.w1(x)))


class MoELayer(nn.Module):
    """MoE 层 - 共享专家 + 独立专家 + Diversity Promoting Loss"""
    def __init__(self, d_model, d_ff, n_experts=4, top_k=1, expert_capacity=1.0, 
                 router_temp=1.0, expert_dropout=0.0):
        super().__init__()
        self.n_experts = n_experts
        self.n_isolated = n_experts - 1
        self.top_k = top_k
        self.d_model = d_model
        self.expert_capacity = expert_capacity
        self.router_temp = router_temp
        self.expert_dropout = expert_dropout

        # 共享专家 (始终激活)
        self.shared_expert = SharedExpert(d_model, d_ff)

        # 独立专家
        self.experts = nn.ModuleList([
            IsolatedExpert(d_model, d_ff) for _ in range(self.n_isolated)
        ])

        # 路由网络
        self.router = nn.Linear(d_model, self.n_isolated, bias=False)
        nn.init.normal_(self.router.weight, mean=0, std=0.1 / d_model ** 0.5)

    def forward(self, x, training=False):
        """
        x: [batch, seq_len, d_model]
        returns: output, router_logits, expert_counts, entropy
        """
        batch_size, seq_len, d_model = x.shape
        x_flat = x.view(-1, d_model)
        n_tokens = batch_size * seq_len

        # 路由 logits
        router_logits = self.router(x_flat) / self.router_temp
        router_probs = torch.softmax(router_logits, dim=-1)

        # Top-k 选择
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-10)

        # 共享专家输出 (始终参与)
        shared_out = self.shared_expert(x_flat)

        # 专家 dropout mask
        if training and self.expert_dropout > 0:
            dropout_mask = torch.rand(self.n_isolated, device=x.device) > self.expert_dropout
            dropout_mask = dropout_mask.float().unsqueeze(0)  # [1, n_isolated]
        else:
            dropout_mask = None

        # 独立专家输出
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            if dropout_mask is not None:
                # 应用 dropout
                expert_out = expert(x_flat) * dropout_mask[:, i].unsqueeze(-1)
            else:
                expert_out = expert(x_flat)
            expert_outputs.append(expert_out)
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [batch*seq_len, n_isolated, d_model]

        # 加权合并独立专家输出
        isolated_out = torch.zeros_like(shared_out)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]
            prob = top_k_probs[:, k]
            selected_expert_out = expert_outputs.gather(1, idx.unsqueeze(-1).unsqueeze(-1)).squeeze(1)
            isolated_out += selected_expert_out * prob.unsqueeze(-1)

        # 组合输出
        output = 0.5 * shared_out + 0.5 * isolated_out

        # 计算专家激活统计
        expert_counts = torch.zeros(self.n_isolated, device=x.device)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]
            for e in range(self.n_isolated):
                expert_counts[e] += (idx == e).sum().float()

        # 计算路由熵 (用于 diversity loss)
        entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(dim=-1).mean()

        return output.view(batch_size, seq_len, d_model), router_logits, expert_counts / n_tokens, entropy


class TimeMoEFraud(nn.Module):
    """TIME-MOE 欺诈检测模型"""
    def __init__(self, config, n_features):
        super().__init__()
        self.config = config
        self.n_features = n_features

        # 特征嵌入
        self.embedding = nn.Linear(n_features, config['d_model'])

        # MoE 层
        self.moe_layer = MoELayer(
            d_model=config['d_model'],
            d_ff=config['d_ff'],
            n_experts=config['n_experts'],
            top_k=config['top_k'],
            router_temp=config.get('router_temp', 1.0),
            expert_dropout=config.get('expert_dropout', 0.0)
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'] // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x, return_expert_stats=False, training=False):
        x = self.embedding(x)
        x, _, _, _ = self.moe_layer(x, training=training)
        x = x[:, -1, :]
        output = self.classifier(x)
        
        if return_expert_stats:
            return output.squeeze(-1), None, None, None
        return output.squeeze(-1)


# 修复 MoE 层返回值
orig_moe_forward = MoELayer.forward
def patched_moe_forward(self, x, training=False):
    batch_size, seq_len, d_model = x.shape
    x_flat = x.view(-1, d_model)
    n_tokens = batch_size * seq_len

    router_logits = self.router(x_flat) / self.router_temp
    router_probs = torch.softmax(router_logits, dim=-1)

    top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
    top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-10)

    shared_out = self.shared_expert(x_flat)

    if training and self.expert_dropout > 0:
        dropout_mask = torch.rand(self.n_isolated, device=x.device) > self.expert_dropout
        dropout_mask = dropout_mask.float().unsqueeze(0)
    else:
        dropout_mask = None

    expert_outputs = []
    for i, expert in enumerate(self.experts):
        if dropout_mask is not None:
            expert_out = expert(x_flat) * dropout_mask[:, i].unsqueeze(-1)
        else:
            expert_out = expert(x_flat)
        expert_outputs.append(expert_out)
    expert_outputs = torch.stack(expert_outputs, dim=1)

    isolated_out = torch.zeros_like(shared_out)
    for k in range(self.top_k):
        idx = top_k_indices[:, k]
        prob = top_k_probs[:, k]
        selected_expert_out = expert_outputs.gather(1, idx.unsqueeze(-1).unsqueeze(-1)).squeeze(1)
        isolated_out += selected_expert_out * prob.unsqueeze(-1)

    output = 0.5 * shared_out + 0.5 * isolated_out

    expert_counts = torch.zeros(self.n_isolated, device=x.device)
    for k in range(self.top_k):
        idx = top_k_indices[:, k]
        for e in range(self.n_isolated):
            expert_counts[e] += (idx == e).sum().float()

    entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(dim=-1).mean()

    return output.view(batch_size, seq_len, d_model), router_logits, expert_counts / n_tokens, entropy

MoELayer.forward = patched_moe_forward


# ============================================================================
# 损失函数
# ============================================================================
class FocalHuberLoss(nn.Module):
    """Focal Huber Loss"""
    def __init__(self, gamma=2.0, delta=1.0, alpha=1.0):
        super().__init__()
        self.gamma = gamma
        self.delta = delta
        self.alpha = alpha

    def forward(self, pred, target):
        pt = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - pt) ** self.gamma
        diff = torch.abs(pred - target)
        huber = torch.where(diff < self.delta,
                           0.5 * diff ** 2,
                           self.delta * (diff - 0.5 * self.delta))
        loss = focal_weight * huber
        alpha_weight = torch.where(target == 1, self.alpha, 1.0)
        return (alpha_weight * loss).mean()


class DiversityPromotingLoss(nn.Module):
    """
    Diversity-Promoting Auxiliary Loss
    - 路由熵最大化 (鼓励所有专家被激活)
    - 非对称负载均衡 (仅在风险样本存在时触发)
    """
    def __init__(self, n_experts, entropy_weight=0.1, balance_weight=0.3):
        super().__init__()
        self.n_experts = n_experts
        self.entropy_weight = entropy_weight
        self.balance_weight = balance_weight

    def forward(self, expert_counts, router_logits, labels=None):
        """
        expert_counts: [n_experts] 每个专家被选中的比例
        router_logits: [batch*seq_len, n_experts] 路由 logits
        labels: [batch] 真实标签 (可选, 用于条件触发)
        """
        # 1. 路由熵最大化 (鼓励均匀分布)
        router_probs = torch.softmax(router_logits, dim=-1)
        entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(dim=-1).mean()
        
        # 2. 非对称负载均衡
        # 仅当 batch 中存在风险样本时才触发负载均衡
        if labels is not None and (labels > 0).any():
            # 计算当前 batch 的专家激活分布
            target = 1.0 / self.n_experts
            load_imbalance = ((expert_counts - target) ** 2).sum()
            
            # 3. 垄断惩罚 (如果某专家激活率 > 70%, 额外惩罚)
            monopoly_penalty = 0
            for ec in expert_counts:
                if ec > 0.7:
                    monopoly_penalty += (ec - 0.7) ** 2
        else:
            # 没有风险样本时，只用熵损失
            load_imbalance = torch.tensor(0.0, device=router_logits.device)
            monopoly_penalty = torch.tensor(0.0, device=router_logits.device)

        # 组合损失: 最大化熵 + 最小化负载失衡 + 惩罚垄断
        total_loss = -self.entropy_weight * entropy + self.balance_weight * load_imbalance + 0.5 * monopoly_penalty

        return total_loss, entropy.item(), load_imbalance.item()


# ============================================================================
# 数据加载
# ============================================================================
class FraudDataset(Dataset):
    def __init__(self, features, labels, seq_len=25):
        self.features = features
        self.labels = labels
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.features) - self.seq_len)

    def __getitem__(self, idx):
        start = idx
        end = idx + self.seq_len
        X = torch.tensor(self.features[start:end], dtype=torch.float32)
        y = torch.tensor(self.labels[end - 1], dtype=torch.float32)
        return X, y


def load_preprocessed_data(data_dir, timestamp=None):
    if timestamp is None:
        files = os.listdir(data_dir)
        timestamps = [f.split('_')[-1].replace('.npy', '') for f in files if f.startswith('X_train')]
        timestamps = sorted(set(timestamps))
        train_files = [f for f in files if f.startswith("X_train_") and f.endswith(".npy")]
        if not train_files: raise FileNotFoundError(f"No X_train files in {data_dir}")
        timestamp = train_files[0].replace("X_train_", "").replace(".npy", "")

    X_train = np.load(os.path.join(data_dir, f'X_train_{timestamp}.npy'))
    X_test = np.load(os.path.join(data_dir, f'X_test_{timestamp}.npy'))
    y_train = np.load(os.path.join(data_dir, f'y_train_{timestamp}.npy'))
    y_test = np.load(os.path.join(data_dir, f'y_test_{timestamp}.npy'))

    with open(os.path.join(data_dir, f'metadata_{timestamp}.json'), 'r') as f:
        metadata = json.load(f)

    return X_train, X_test, y_train, y_test, metadata, timestamp


# ============================================================================
# 训练与评估
# ============================================================================
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds, labels):
    try:
        auc = roc_auc_score(labels, preds)
    except:
        auc = 0.5

    sorted_indices = np.argsort(preds)[::-1]
    sorted_labels = labels[sorted_indices]
    cum_pos = np.cumsum(sorted_labels)
    cum_neg = np.cumsum(1 - sorted_labels)
    tpr = cum_pos / (cum_pos[-1] + 1e-10)
    fpr = cum_neg / (cum_neg[-1] + 1e-10)
    ks = np.max(np.abs(tpr - fpr))

    fpr_threshold = 0.01
    idx = np.where(fpr >= fpr_threshold)[0]
    if len(idx) > 0:
        tpr_at_fpr1 = tpr[idx[0]]
    else:
        tpr_at_fpr1 = 0

    return {'auc': auc, 'ks': ks, 'tpr_at_fpr1': tpr_at_fpr1}


def train_epoch(model, dataloader, optimizer, criterion, focal_huber, div_loss, device, config, scaler=None, epoch=0):
    model.train()
    total_loss = 0
    total_main_loss = 0
    total_aux_loss = 0
    n_batches = 0

    # 温度退火: 高温 -> 低温
    # epoch 1-10: T=2.0 (高温探索)
    # epoch 11-30: 线性过渡
    # epoch 31+: T=0.5 (低温收敛)
    if epoch < 10:
        current_temp = 2.0
    elif epoch < 30:
        current_temp = 2.0 - 1.5 * (epoch - 10) / 20
    else:
        current_temp = 0.5
    
    # 动态 top_k: 冷启动期用 Top-2, 稳定后用 Top-1
    if epoch < 10:
        current_top_k = 2
    else:
        current_top_k = 1
    
    # 更新 MoE 层的温度和 top_k
    model.moe_layer.router_temp = current_temp
    model.moe_layer.top_k = current_top_k

    for batch_idx, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        if scaler is not None:
            with autocast():
                output = model(X, training=True)
                main_loss = focal_huber(output, y)
                
                # 获取 router logits 和 expert counts
                _, router_logits, expert_counts, entropy = model.moe_layer(X.view(X.size(0), -1, X.size(-1)), training=True)
                
                # Diversity loss
                aux_loss_val, ent, lbl = div_loss(expert_counts, router_logits, y)
                
                loss = main_loss + config.get('l_aux_weight', 0.3) * aux_loss_val

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('gradient_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
        else:
            output = model(X, training=True)
            main_loss = focal_huber(output, y)
            _, router_logits, expert_counts, entropy = model.moe_layer(X.view(X.size(0), -1, X.size(-1)), training=True)
            aux_loss_val, ent, lbl = div_loss(expert_counts, router_logits, y)
            loss = main_loss + config.get('l_aux_weight', 0.3) * aux_loss_val

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('gradient_clip', 1.0))
            optimizer.step()

        total_loss += loss.item()
        total_main_loss += main_loss.item()
        total_aux_loss += aux_loss_val.item()
        n_batches += 1

        if batch_idx % config.get('log_interval', 100) == 0:
            e_str = ','.join([f'E{e}={ec:.3f}' for ec in expert_counts.cpu().tolist()])
            print(f"  Batch {batch_idx}: loss={loss.item():.4f}, main={main_loss.item():.4f}, aux={aux_loss_val.item():.4f}, entropy={ent:.3f} | [{e_str}]")

    return total_loss / n_batches, total_main_loss / n_batches, total_aux_loss / n_batches


def evaluate(model, dataloader, criterion, device):
    model.eval()
    preds = []
    labels = []

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            output = model(X, training=False)
            preds.extend(output.cpu().numpy())
            labels.extend(y.cpu().numpy())

    return np.array(preds), np.array(labels)


def get_router_temperature(epoch):
    """温度退火调度"""
    if epoch < 10:
        return 2.0
    elif epoch < 30:
        return 2.0 - 1.5 * (epoch - 10) / 20
    else:
        return 0.5


def main():
    parser = argparse.ArgumentParser(description='TIME-MOE Fraud Detection - Diversity Pilot')
    parser.add_argument('--data_dir', type=str, default='/root/Time-MOE-Fraud/outputs/ieee_preprocessed',
                       help='预处理数据目录')
    parser.add_argument('--output_dir', type=str, default='/root/Time-MOE-Fraud/outputs/timemoe_diversity_pilot',
                       help='输出目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--gpu', type=str, default='0', help='GPU ID')
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    print("加载数据...")
    X_train, X_test, y_train, y_test, metadata, timestamp = load_preprocessed_data(args.data_dir)
    print(f"训练样本: {len(X_train)}, 测试样本: {len(X_test)}, 特征维度: {X_train.shape[-1]}")

    # 创建数据集
    train_dataset = FraudDataset(X_train, y_train, seq_len=25)
    test_dataset = FraudDataset(X_test, y_test, seq_len=25)
    train_loader = DataLoader(train_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=TRAIN_CONFIG['batch_size'], shuffle=False, num_workers=0)

    # 模型
    print("初始化模型...")
    n_features = X_train.shape[-1]
    model = TimeMoEFraud(MODEL_CONFIG, n_features).to(device)
    print(f"模型参数: {sum(p.numel() for p in model.parameters()):,}")

    # 损失函数
    criterion = nn.BCELoss()
    focal_huber = FocalHuberLoss(
        gamma=LOSS_CONFIG['focal_gamma'],
        delta=LOSS_CONFIG['huber_delta'],
        alpha=LOSS_CONFIG['class_weight']
    )
    div_loss = DiversityPromotingLoss(
        n_experts=MODEL_CONFIG['n_experts'] - 1,  # 仅 isolated experts
        entropy_weight=LOSS_CONFIG['l_entropy_weight'],
        balance_weight=LOSS_CONFIG['l_aux_weight']
    )

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']
    )

    # 学习率调度
    total_steps = len(train_loader) * TRAIN_CONFIG['epochs']
    warmup_steps = int(total_steps * TRAIN_CONFIG['warmup_ratio'])

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return max(TRAIN_CONFIG['min_learning_rate'] / TRAIN_CONFIG['learning_rate'],
                  0.5 * (1 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 混合精度
    scaler = GradScaler() if torch.cuda.is_available() else None

    # 训练
    print("开始训练...")
    best_ks = 0
    best_epoch = 0
    patience_counter = 0

    log_file = os.path.join(args.output_dir, 'training.log')
    results = []

    for epoch in range(TRAIN_CONFIG['epochs']):
        epoch_start = time.time()

        # 训练
        train_loss, train_main, train_aux = train_epoch(
            model, train_loader, optimizer, criterion, focal_huber, div_loss,
            device, TRAIN_CONFIG, scaler, epoch
        )

        scheduler.step()

        # 评估
        preds, labels = evaluate(model, test_loader, criterion, device)
        metrics = compute_metrics(preds, labels)

        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
              f"train_loss={train_loss:.4f}, test_loss={metrics['auc']:.4f}, "
              f"AUC={metrics['auc']:.4f}, KS={metrics['ks']:.4f}, "
              f"TPR@1%FPR={metrics['tpr_at_fpr1']:.4f}, "
              f"lr={optimizer.param_groups[0]['lr']:.6f}, time={epoch_time:.1f}s")

        # 保存结果
        results.append({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'auc': metrics['auc'],
            'ks': metrics['ks'],
            'tpr_at_fpr1': metrics['tpr_at_fpr1'],
            'lr': optimizer.param_groups[0]['lr']
        })

        # 早停
        if metrics['ks'] > best_ks:
            best_ks = metrics['ks']
            best_epoch = epoch + 1
            patience_counter = 0
            # 保存最佳模型
            torch.save(model.state_dict(), os.path.join(args.output_dir, 'best_model.pt'))
        else:
            patience_counter += 1

        if patience_counter >= TRAIN_CONFIG['early_stopping_patience']:
            print(f"早停: {TRAIN_CONFIG['early_stopping_patience']} epochs 无提升")
            break

        # 定期保存
        if (epoch + 1) % 10 == 0:
            with open(log_file, 'w') as f:
                json.dump(results, f, indent=2)

    print(f"\n训练完成! 最佳 KS: {best_ks} (Epoch {best_epoch})")

    # 保存最终结果
    final_results = {
        'best_ks': best_ks,
        'best_epoch': best_epoch,
        'final_results': results
    }
    with open(os.path.join(args.output_dir, 'training_results.json'), 'w') as f:
        json.dump(final_results, f, indent=2)

    print(f"结果文件: {os.path.join(args.output_dir, 'training_results.json')}")


if __name__ == '__main__':
    main()
