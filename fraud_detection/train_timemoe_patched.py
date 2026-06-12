#!/usr/bin/env python3
"""
TIME-MOE 欺诈检测训练脚本
基于 TIME-MOE 架构 + Focal Huber Loss

完整实验配置:
- 模型: d_model=256, n_layers=6, n_heads=8, n_experts=5
- 损失: Focal Huber Loss + L_aux (路由平衡)
- 优化: AdamW, cosine LR, warmup
- 评估: AUC, KS, TPR@1%FPR

使用方式:
    python src/train_timemoe_fraud.py --data_dir <预处理数据目录>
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
    'n_experts': 5,          # 1 shared + 4 isolated (文档建议)
    'top_k': 2,              # Top-2 路由 (文档建议,防止路由崩溃)
    'dropout': 0.1,
    'activation': 'gelu',
    'router_temp': 2.0,      # 路由器温度2.0 (文档建议, 更平滑)
}

TRAIN_CONFIG = {
    'batch_size': 512,
    'learning_rate': 1e-4,
    'min_learning_rate': 5e-5,
    'weight_decay': 0.1,
    'warmup_ratio': 0.1,
    'epochs': 100,
    'early_stopping_patience': 10,
    'gradient_clip': 1.0,
    'log_interval': 100,
    'eval_interval': 1,
}

LOSS_CONFIG = {
    'focal_gamma': 2.0,
    'huber_delta': 1.0,
    'l_aux_weight': 0.3,     # 降低 L_aux 权重
    'l_entropy_weight': 0.1,  # 新增: 熵损失权重 (鼓励专家多样性)
    'class_weight': 15.0,    # 欺诈样本权重 (约 1:15 不平衡)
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
    """MoE 层 - 共享专家 + 独立专家"""
    def __init__(self, d_model, d_ff, n_experts=4, top_k=1, expert_capacity=1.0, router_temp=1.0):
        super().__init__()
        self.n_experts = n_experts
        self.n_isolated = n_experts - 1  # 共享专家不计入路由
        self.top_k = top_k
        self.d_model = d_model
        self.expert_capacity = expert_capacity
        self.router_temp = router_temp  # 路由器温度，控制 softmax 平滑度

        # 共享专家 (始终激活)
        self.shared_expert = SharedExpert(d_model, d_ff)

        # 独立专家
        self.experts = nn.ModuleList([
            IsolatedExpert(d_model, d_ff) for _ in range(self.n_isolated)
        ])

        # 路由网络 - 使用较小的初始化权重确保初始均匀路由
        self.router = nn.Linear(d_model, self.n_isolated, bias=False)
        # 平衡初始化: 使所有专家初始激活概率接近均匀分布
        nn.init.normal_(self.router.weight, mean=0, std=0.1 / d_model ** 0.5)

    def forward(self, x):
        """
        x: [batch, seq_len, d_model]
        returns: output, routing_logits, expert_indices
        """
        batch_size, seq_len, d_model = x.shape

        # 展平以进行路由计算
        x_flat = x.view(-1, d_model)  # [batch*seq_len, d_model]
        n_tokens = batch_size * seq_len

        # 路由 logits (除以温度控制 softmax 平滑度)
        router_logits = self.router(x_flat) / self.router_temp  # [batch*seq_len, n_isolated]
        router_probs = torch.softmax(router_logits, dim=-1)

        # Top-k 选择
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / (top_k_probs.sum(dim=-1, keepdim=True) + 1e-10)

        # 共享专家输出 (始终参与)
        shared_out = self.shared_expert(x_flat)  # [batch*seq_len, d_model]

        # 独立专家输出
        expert_outputs = [expert(x_flat) for expert in self.experts]
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [batch*seq_len, n_isolated, d_model]

        # 加权合并独立专家输出 (向量化)
        # top_k_indices: [batch*seq_len, top_k]
        # top_k_probs: [batch*seq_len, top_k]
        # expert_outputs: [batch*seq_len, n_isolated, d_model]
        isolated_out = torch.zeros_like(shared_out)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]  # [batch*seq_len]
            prob = top_k_probs[:, k]   # [batch*seq_len]
            # 使用 gather 进行向量化选择
            # expert_outputs: [batch*seq_len, n_isolated, d_model]
            # idx.unsqueeze(-1).unsqueeze(-1): [batch*seq_len, 1, 1]
            # gather(1, idx): [batch*seq_len, 1, d_model] -> squeeze -> [batch*seq_len, d_model]
            selected_expert_out = expert_outputs.gather(1, idx.unsqueeze(-1).unsqueeze(-1)).squeeze(1)
            isolated_out += selected_expert_out * prob.unsqueeze(-1)

        # 组合输出: 0.5 * shared + 0.5 * routed
        output = 0.5 * shared_out + 0.5 * isolated_out

        # 计算专家激活统计 (用于 L_aux)
        expert_counts = torch.zeros(self.n_isolated, device=x.device)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]
            for e in range(self.n_isolated):
                expert_counts[e] += (idx == e).sum().float()

        return output.view(batch_size, seq_len, d_model), router_logits, expert_counts / n_tokens


class TimeMoEFraud(nn.Module):
    """TIME-MOE 欺诈检测模型"""
    def __init__(self, config, n_features):
        super().__init__()
        self.config = config
        self.n_features = n_features

        # 特征嵌入
        self.embedding = nn.Linear(n_features, config['d_model'])

        # 子空间投影 (物理分区)
        # 0~111D: 基础特征
        # 112~191D: 图谱特征
        # 192~255D: 加速度特征
        self.register_buffer('subspace_mask_base',
                            torch.cat([torch.ones(112), torch.zeros(144)]).bool())
        self.register_buffer('subspace_mask_graph',
                            torch.cat([torch.zeros(112), torch.ones(80), torch.zeros(64)]).bool())
        self.register_buffer('subspace_mask_accel',
                            torch.cat([torch.zeros(192), torch.ones(64)]).bool())

        # Transformer 编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['d_model'],
            nhead=config['n_heads'],
            dim_feedforward=config['d_ff'],
            dropout=config['dropout'],
            batch_first=True,
            activation=config['activation'],
        )
        self.encoder_layers = nn.TransformerEncoder(encoder_layer, num_layers=config['n_layers'])

        # MoE 层
        self.moe_layer = MoELayer(
            d_model=config['d_model'],
            d_ff=config['d_ff'],
            n_experts=config['n_experts'],
            top_k=config['top_k'],
            router_temp=config.get('router_temp', 1.0)
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config['d_model'], config['d_model'] // 2),
            nn.ReLU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['d_model'] // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x, return_expert_stats=False):
        """
        x: [batch, seq_len, n_features]
        """
        # 嵌入
        x = self.embedding(x)  # [batch, seq_len, d_model]

        # Transformer 编码器
        x = self.encoder_layers(x)

        # MoE 层
        x, router_logits, expert_counts = self.moe_layer(x)

        # 取最后一个时间步
        x = x[:, -1, :]  # [batch, d_model]

        # 分类
        output = self.classifier(x)  # [batch, 1]

        if return_expert_stats:
            return output.squeeze(-1), router_logits, expert_counts
        return output.squeeze(-1)


# ============================================================================
# 损失函数
# ============================================================================
class FocalHuberLoss(nn.Module):
    """Focal Huber Loss - 结合 Focal Loss 和 Huber Loss"""
    def __init__(self, gamma=2.0, delta=1.0, alpha=1.0):
        super().__init__()
        self.gamma = gamma
        self.delta = delta
        self.alpha = alpha

    def forward(self, pred, target):
        """
        pred: [batch] 预测概率 (0-1)
        target: [batch] 真实标签 (0或1)
        """
        # 计算 pt (不使用 BCE，直接用 pred)
        pt = torch.where(target == 1, pred, 1 - pred)

        # Focal weight
        focal_weight = (1 - pt) ** self.gamma

        # Huber 损失 (smooth L1)
        diff = torch.abs(pred - target)
        huber = torch.where(diff < self.delta,
                           0.5 * diff ** 2,
                           self.delta * (diff - 0.5 * self.delta))

        # 组合
        loss = focal_weight * huber

        # Alpha weighting for positive class
        alpha_weight = torch.where(target == 1, self.alpha, 1.0)

        return (alpha_weight * loss).mean()


class AuxLoadBalanceLoss(nn.Module):
    """辅助负载平衡损失 - 防止路由崩塌 + Diversity Promoting"""
    def __init__(self, n_experts, alpha=1e-2, entropy_weight=0.1):
        super().__init__()
        self.n_experts = n_experts
        self.alpha = alpha
        self.entropy_weight = entropy_weight

    def forward(self, expert_counts, router_probs, labels=None):
        """
        expert_counts: [n_experts] 每个专家被选中的比例
        router_probs: [batch*seq_len, n_experts] 路由概率
        labels: [batch] 真实标签 (可选, 用于条件触发)
        """
        # 1. 路由熵最大化 (鼓励均匀分布)
        entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(dim=-1).mean()
        
        # 2. 负载均衡: 鼓励均匀分布
        target = 1.0 / self.n_experts
        load_imbalance = ((expert_counts - target) ** 2).sum()
        
        # 3. 垄断惩罚 (如果某专家激活率 > 70%, 额外惩罚)
        monopoly_penalty = 0
        for ec in expert_counts:
            if ec > 0.7:
                monopoly_penalty += (ec - 0.7) ** 2

        # 组合损失: 最大化熵 (负) + 最小化负载失衡 + 惩罚垄断
        total_loss = -self.entropy_weight * entropy + self.alpha * load_imbalance + 0.5 * monopoly_penalty

        return total_loss


# ============================================================================
# 数据加载
# ============================================================================
class FraudDataset(Dataset):
    """欺诈检测数据集"""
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
    """加载预处理数据"""
    if timestamp is None:
        # 找到最新的数据文件
        files = os.listdir(data_dir)
        train_files = [f for f in files if f.startswith('X_train_') and f.endswith('.npy')]
        timestamp = train_files[0].replace('X_train_', '').replace('.npy', '')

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
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds, labels):
    """计算评估指标"""
    try:
        auc = roc_auc_score(labels, preds)
    except:
        auc = 0.5

    # 计算 KS
    sorted_indices = np.argsort(preds)[::-1]
    sorted_labels = labels[sorted_indices]
    cum_pos = np.cumsum(sorted_labels)
    cum_neg = np.cumsum(1 - sorted_labels)
    tpr = cum_pos / (cum_pos[-1] + 1e-10)
    fpr = cum_neg / (cum_neg[-1] + 1e-10)
    ks = np.max(np.abs(tpr - fpr))

    # TPR @ 1% FPR
    fpr_threshold = 0.01
    idx = np.where(fpr >= fpr_threshold)[0]
    if len(idx) > 0:
        tpr_at_fpr1 = tpr[idx[0]]
    else:
        tpr_at_fpr1 = 0

    return {
        'auc': auc,
        'ks': ks,
        'tpr_at_fpr1': tpr_at_fpr1,
        'pred_mean': preds.mean(),
        'pred_std': preds.std()
    }


def train_epoch(model, dataloader, optimizer, criterion, focal_huber, aux_loss, device, config, scaler=None, epoch=0):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    n_samples = 0

    # 温度退火: 高温 -> 低温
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

        # 前向 (混合精度)
        if scaler is not None:
            with autocast():
                output, router_logits, expert_counts = model(X, return_expert_stats=True)
                loss_main = focal_huber(output, y)
                loss_aux = aux_loss(expert_counts, torch.softmax(router_logits, dim=-1), y)
                loss = loss_main + LOSS_CONFIG['l_aux_weight'] * loss_aux

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            scaler.step(optimizer)
            scaler.update()
        else:
            output, router_logits, expert_counts = model(X, return_expert_stats=True)
            loss_main = focal_huber(output, y)
            loss_aux = aux_loss(expert_counts, torch.softmax(router_logits, dim=-1), y)
            loss = loss_main + LOSS_CONFIG['l_aux_weight'] * loss_aux

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
            optimizer.step()

        total_loss += loss.item() * len(y)
        n_samples += len(y)

        if batch_idx % config['log_interval'] == 0:
            #记录专家激活比例
            expert_str = ','.join([f'E{i}={ec.item():.3f}' for i, ec in enumerate(expert_counts)])
            print(f"  Batch {batch_idx}: loss={loss.item():.4f}, main={loss_main.item():.4f}, aux={loss_aux.item():.4f} | [{expert_str}]")

    return total_loss / n_samples


def evaluate(model, dataloader, criterion, device):
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    n_samples = 0

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)

            output = model(X)
            loss = criterion(output, y)

            total_loss += loss.item() * len(y)
            n_samples += len(y)

            all_preds.append(output.cpu().numpy())
            all_labels.append(y.cpu().numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / n_samples

    return metrics


# ============================================================================
# 主函数
# ============================================================================
def main():
    parser = argparse.ArgumentParser(description='TIME-MOE 欺诈检测训练')

    parser.add_argument('--data_dir', type=str,
                        default='/Users/matt/Exp/outputs/ieee_preprocessed',
                        help='预处理数据目录')
    parser.add_argument('--output_dir', type=str,
                        default='/Users/matt/Exp/outputs/timemoe_fraud',
                        help='输出目录')
    parser.add_argument('--timestamp', type=str, default=None,
                        help='数据时间戳 (None=自动选择最新)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU ID')
    parser.add_argument('--resume', type=str, default=None,
                        help='恢复检查点路径')

    args = parser.parse_args()

    # 设置
    set_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    print("\n加载预处理数据...")
    X_train, X_test, y_train, y_test, metadata, ts = load_preprocessed_data(
        args.data_dir, args.timestamp
    )
    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")
    print(f"特征维度: {metadata['n_features']}")
    print(f"欺诈率: train={metadata['fraud_rate_train']:.4f}, test={metadata['fraud_rate_test']:.4f}")

    n_features = metadata['n_features']
    seq_len = metadata['seq_len']

    # 创建数据加载器
    train_dataset = FraudDataset(X_train, y_train, seq_len=seq_len)
    test_dataset = FraudDataset(X_test, y_test, seq_len=seq_len)

    train_loader = DataLoader(train_dataset, batch_size=TRAIN_CONFIG['batch_size'],
                             shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=TRAIN_CONFIG['batch_size'],
                            shuffle=False, num_workers=0, pin_memory=True)

    print(f"训练批次数: {len(train_loader)}, 测试批次数: {len(test_loader)}")

    # 创建模型
    print("\n初始化模型...")
    model = TimeMoEFraud(MODEL_CONFIG, n_features).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}, 可训练: {trainable_params:,}")

    # 损失函数
    focal_huber = FocalHuberLoss(
        gamma=LOSS_CONFIG['focal_gamma'],
        delta=LOSS_CONFIG['huber_delta'],
        alpha=LOSS_CONFIG['class_weight']
    ).to(device)

    criterion = nn.BCELoss()
    aux_loss = AuxLoadBalanceLoss(n_experts=MODEL_CONFIG['n_experts'] - 1, 
                                    alpha=LOSS_CONFIG['l_aux_weight'],
                                    entropy_weight=LOSS_CONFIG.get('l_entropy_weight', 0.1)).to(device)

    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay']
    )

    # 学习率调度器 (cosine with warmup)
    total_steps = len(train_loader) * TRAIN_CONFIG['epochs']
    warmup_steps = int(total_steps * TRAIN_CONFIG['warmup_ratio'])

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return max(TRAIN_CONFIG['min_learning_rate'] / TRAIN_CONFIG['learning_rate'],
                      0.5 * (1 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # 混合精度
    scaler = GradScaler() if device.type == 'cuda' else None

    # 恢复检查点
    start_epoch = 0
    best_ks = 0
    patience_counter = 0

    if args.resume and os.path.exists(args.resume):
        print(f"恢复检查点: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_ks = checkpoint.get('best_ks', 0)

    # 训练循环
    print("\n开始训练...")
    results = {
        'config': {
            'model': MODEL_CONFIG,
            'train': TRAIN_CONFIG,
            'loss': LOSS_CONFIG,
        },
        'train_metrics': [],
        'test_metrics': [],
        'lr_history': [],
    }

    for epoch in range(start_epoch, TRAIN_CONFIG['epochs']):
        epoch_start = time.time()

        # 训练
        train_loss = train_epoch(model, train_loader, optimizer,
                                criterion, focal_huber, aux_loss, device,
                                TRAIN_CONFIG, scaler, epoch)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # 评估
        if (epoch + 1) % TRAIN_CONFIG['eval_interval'] == 0:
            test_metrics = evaluate(model, test_loader, criterion, device)
            test_metrics['epoch'] = epoch + 1
            test_metrics['train_loss'] = train_loss
            test_metrics['lr'] = current_lr

            print(f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
                  f"train_loss={train_loss:.4f}, test_loss={test_metrics['loss']:.4f}, "
                  f"AUC={test_metrics['auc']:.4f}, KS={test_metrics['ks']:.4f}, "
                  f"TPR@1%FPR={test_metrics['tpr_at_fpr1']:.4f}, "
                  f"lr={current_lr:.6f}, time={time.time()-epoch_start:.1f}s")

            results['train_metrics'].append({'epoch': epoch+1, 'loss': train_loss})
            results['test_metrics'].append(test_metrics)
            results['lr_history'].append(current_lr)

            # 早停
            if test_metrics['ks'] > best_ks:
                best_ks = test_metrics['ks']
                patience_counter = 0

                # 保存最佳模型
                checkpoint_path = os.path.join(args.output_dir, f'best_model_ks{best_ks:.4f}.pt')
                torch.save({
                    'epoch': epoch,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_ks': best_ks,
                    'metrics': test_metrics,
                }, checkpoint_path)
                print(f"  保存最佳模型: KS={best_ks:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= TRAIN_CONFIG['early_stopping_patience']:
                    print(f"早停: {patience_counter} epochs 无提升")
                    break

        else:
            print(f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
                  f"train_loss={train_loss:.4f}, lr={current_lr:.6f}, time={time.time()-epoch_start:.1f}s")

    # 保存最终结果
    output_file = os.path.join(args.output_dir, f'training_results_{ts}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✅ 训练完成!")
    print(f"最佳 KS: {best_ks:.4f}")
    print(f"结果文件: {output_file}")


if __name__ == '__main__':
    main()