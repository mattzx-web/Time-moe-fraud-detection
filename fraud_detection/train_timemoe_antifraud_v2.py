#!/usr/bin/env python3
"""
Time-MoE Anti-Fraud V2: 全栈升级版反诈模型
============================================
彻底解决盘古羲和方案在跨时间（OOT）测试时的分布偏移问题。

四大核心创新:
1. 特征防腐 (Feature Anti-Corrosion): 用相对动态统计替代绝对值特征
2. 因果时序差分 Backbone: 严格时间轴差分 + Last-Token 池化
3. 混合专家路由: Shared Expert + Sparse Experts + PAD 掩码隔离
4. 时间衰减 Focal Loss: 指数衰减，近期样本权重更高

数学核心:
- 金额偏离度: Norm_Amount_t = (Amount_t - μ_28d) / (σ_28d + ε)
- 时间衰减: W_t = e^(-λ · ΔT), 半衰期 90 天
"""

import os
import sys
import json
import time
import math
import argparse
import random
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler

from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score


# ============================================================================
# 核心配置
# ============================================================================

MODEL_CONFIG = {
    'input_dim': 64,         # 防腐特征维度
    'hidden_dim': 256,       # 隐藏层维度
    'num_layers': 6,         # Transformer 层数
    'num_heads': 8,          # 注意力头数
    'num_experts': 8,        # 稀疏专家数量
    'top_k': 2,              # Top-K 路由
    'shared_dim_ff': 512,    # Shared Expert FF 维度
    'expert_dim_ff': 256,    # Sparse Expert FF 维度
    'expert_capacity_factor': 1.25,  # 每个专家可接收的相对容量
    'dropout': 0.1,
    'router_temp': 2.0,      # 路由器温度 (更平滑的 softmax)
    'max_seq_len': 128,      # 序列最大长度 (Left-Padding 对齐)
}

TRAIN_CONFIG = {
    'batch_size': 512,
    'learning_rate': 5e-5,
    'min_lr': 1e-5,
    'weight_decay': 0.01,
    'warmup_ratio': 0.1,
    'epochs': 100,
    'early_stopping_patience': 15,
    'gradient_clip': 1.0,
    'log_interval': 50,
    'eval_interval': 1,
    'seed': 42,
    'top_k_switch_epoch': 20,
    'top_k_before_switch': 2,
    'top_k_after_switch': 1,
    'router_temp_warmup_epochs': 10,
    'router_temp_cooldown_epochs': 30,
    'router_temp_high': 2.0,
    'router_temp_low': 0.5,
    'best_metric': 'auc',
}

LOSS_CONFIG = {
    'focal_gamma': 2.0,
    'focal_alpha': 0.75,        # 欺诈类权重
    'huber_delta': 1.0,
    'l_aux_weight': 0.5,        # 路由平衡损失权重 (增强至0.5,防止专家垄断)
    'decay_lambda': 0.025,      # 时间衰减系数 (半衰期 ~28 天)
    'half_life_days': 28,       # 半衰期 (天)
}

# ============================================================================
# 创新点 1: 特征防腐模块 (Feature Anti-Corrosion)
# ============================================================================

class AntiCorrosionFeatureEngineering:
    """
    特征防腐: 将绝对值特征转换为相对动态统计特征
    
    核心思想: 黑产明年更换了全新的绝对金额和作案频率,
    但"相对日常行为的异动突兀感"在数学结构上完全同分布。
    
    生成的防腐特征:
    - Norm_Amount: 金额偏离度 = (Amount - μ_28d) / (σ_28d + ε)
    - Freq_Deviation: 交易频次偏离度
    - Amount_Trend: 金额趋势 (短期 vs 长期均值)
    - Time_Gap_Ratio: 时间间隔比例 (当前 vs 历史均值)
    """

    def __init__(self, history_days: int = 28, epsilon: float = 1e-6):
        self.history_days = history_days
        self.epsilon = epsilon
        
        # 基础特征索引 (假设输入按此顺序排列)
        # 0: amount, 1: time_diff, 2: cashnote_type, 3: drcrf, 4: balance, ...
        self.base_amount_idx = 0
        self.base_time_diff_idx = 1
        self.base_cashnote_idx = 2
        self.base_drcrf_idx = 3
        self.base_balance_idx = 4

    def compute_baseline_stats(self, transaction_sequence: np.ndarray) -> dict:
        """
        从历史交易序列计算基线统计量
        
        Args:
            transaction_sequence: [seq_len, raw_features] 原始交易序列
            
        Returns:
            dict: 基线统计量
        """
        if len(transaction_sequence) < 2:
            return {
                'amount_mean': transaction_sequence[:, self.base_amount_idx].mean() if len(transaction_sequence) > 0 else 0,
                'amount_std': transaction_sequence[:, self.base_amount_idx].std() if len(transaction_sequence) > 0 else 1,
                'time_diff_mean': transaction_sequence[:, self.base_time_diff_idx].mean() if len(transaction_sequence) > 0 else 3600,
                'freq_per_day': len(transaction_sequence) / max(1, self.history_days),
            }
        
        amounts = transaction_sequence[:, self.base_amount_idx]
        time_diffs = transaction_sequence[:, self.base_time_diff_idx]
        
        return {
            'amount_mean': amounts.mean(),
            'amount_std': amounts.std() + self.epsilon,
            'time_diff_mean': time_diffs.mean() + self.epsilon,
            'freq_per_day': len(transaction_sequence) / max(1, self.history_days),
            'balance_mean': transaction_sequence[:, self.base_balance_idx].mean() if self.base_balance_idx < transaction_sequence.shape[1] else 0,
            'balance_std': transaction_sequence[:, self.base_balance_idx].std() + self.epsilon if self.base_balance_idx < transaction_sequence.shape[1] else 1,
        }

    def transform(self, transaction_sequence: np.ndarray, baseline_stats: dict = None) -> np.ndarray:
        """
        将原始交易序列转换为防腐特征序列
        
        Args:
            transaction_sequence: [seq_len, raw_features] 原始交易序列
            baseline_stats: 可选的预计算基线统计量
            
        Returns:
            np.ndarray: [seq_len, anti_corrosion_features] 防腐特征
        """
        seq_len = len(transaction_sequence)
        
        if baseline_stats is None:
            baseline_stats = self.compute_baseline_stats(transaction_sequence)
        
        anti_features = []
        
        for t in range(seq_len):
            current = transaction_sequence[t]
            history = transaction_sequence[:t+1]  # 截至当前的所有历史
            
            amount = current[self.base_amount_idx]
            time_diff = current[self.base_time_diff_idx]
            cashnote = current[self.base_cashnote_idx]
            drcrf = current[self.base_drcrf_idx]
            balance = current[self.base_balance_idx] if self.base_balance_idx < len(current) else 0
            
            # ---- 核心防腐特征 ----
            
            # 1. 金额偏离度 (核心!)
            # 即使黑产换金额, 相对于用户日常的偏离度不变
            norm_amount = (amount - baseline_stats['amount_mean']) / baseline_stats['amount_std']
            
            # 2. 余额偏离度
            norm_balance = (balance - baseline_stats.get('balance_mean', 0)) / baseline_stats.get('balance_std', 1)
            
            # 3. 交易频次偏离度
            # 当前时间间隔 vs 历史平均时间间隔
            freq_deviation = time_diff / baseline_stats['time_diff_mean']
            freq_deviation = np.clip(freq_deviation, 0.1, 10.0)  # 防止极端值
            freq_deviation = np.log(freq_deviation + 1)  # 对数变换
            
            # 4. 金额趋势: 短期均值 vs 长期均值的偏离
            short_window = min(5, len(history))
            short_mean = history[-short_window:, self.base_amount_idx].mean()
            amount_trend = (short_mean - baseline_stats['amount_mean']) / baseline_stats['amount_std']
            
            # 5. 加速度: 连续金额的变化率
            if t > 0:
                prev_amount = transaction_sequence[t-1][self.base_amount_idx]
                amount_delta = amount - prev_amount
                amount_accel = amount_delta / (baseline_stats['amount_std'] + self.epsilon)
            else:
                amount_accel = 0.0
            
            # 6. 瞬时金额 (标准化, 不参与跨时间比较)
            amt_log = np.log1p(np.clip(amount, 0, 1e6))
            
            # 7. 时间相对位置 (周期性编码)
            # 假设 time_diff 携带了时间信息
            time_cumsum = transaction_sequence[:t+1, self.base_time_diff_idx].sum() if t > 0 else 0
            hour_of_day = (time_cumsum % 86400) / 86400  # 0-1 之间的小时位置
            hour_sin = np.sin(2 * np.pi * hour_of_day)
            hour_cos = np.cos(2 * np.pi * hour_of_day)
            
            # 8. 是否首次出现大额 (相对于历史)
            is_large_amount = 1.0 if amount > baseline_stats['amount_mean'] + 2 * baseline_stats['amount_std'] else 0.0
            
            # 9. 陌生人交易标志 (如果数据中有)
            is_common = current[5] if len(current) > 5 else 1.0  # 默认 common
            
            # 10. 借贷方向 (保持原始编码, 不需要防腐)
            
            # 拼接特征向量
            feat = [
                norm_amount,        # 0: 金额偏离度 (核心!)
                norm_balance,       # 1: 余额偏离度
                freq_deviation,     # 2: 频次偏离度
                amount_trend,       # 3: 金额趋势
                amount_accel,       # 4: 金额加速度
                amt_log,            # 5: 对数金额
                hour_sin,           # 6: 小时正弦
                hour_cos,           # 7: 小时余弦
                is_large_amount,    # 8: 大额标志
                is_common,          # 9: 熟人/陌生人
                cashnote,           # 10: 交易类型 (categorical)
                drcrf,              # 11: 借贷方向 (categorical)
                np.log1p(time_diff / 3600),  # 12: 对数时间间隔 (小时)
            ]
            
            anti_features.append(feat)
        
        return np.array(anti_features, dtype=np.float32)


# ============================================================================
# 创新点 2: 因果时序差分嵌入层 (Causal Temporal Difference)
# ============================================================================

class CausalTemporalDiffEmbedding(nn.Module):
    """
    因果时序差分嵌入层
    
    核心改进:
    1. 严格在时间轴 (dim=1) 做一阶差分, 捕捉金额/频率的瞬时暴增趋势
    2. 必须在时间轴左侧 (过去) 补 0, 确保当前时步不会看到未来的差分
    3. 多通道物理拼接: inputs_embeds + diff_x
    
    这解决了原 Time-MoE 代码中 torch.diff 的轴污染问题。
    """
    
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # 特征投影层
        self.feature_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        
        # 差分通道投影
        self.diff_proj = nn.Linear(input_dim, hidden_dim, bias=False)
        
        # 可学习的缩放因子 (让模型学习差分的重要性)
        self.diff_scale = nn.Parameter(torch.ones(1))
        
        # LayerNorm 稳定训练
        self.layer_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, S, input_dim] 输入特征 (防腐特征)
            
        Returns:
            torch.Tensor: [B, S, hidden_dim] 嵌入后的隐藏状态
        """
        # 主通道嵌入
        inputs_embeds = self.feature_proj(x)
        
        # ---- 关键: 在时间轴 (dim=1) 做严格因果差分 ----
        # torch.diff 默认沿 dim=-1 (即最后一个维度) 计算
        # 我们需要沿 dim=1 (时间轴) 计算
        # diff_x[t] = x[t] - x[t-1], 形状: [B, S-1, input_dim]
        diff_x = torch.diff(x, dim=1)
        
        # 因果守护: 必须在左侧补 0, 不能在右侧
        # 这确保当前时间步只看到过去的差分, 不泄露未来信息
        diff_x = F.pad(diff_x, (0, 0, 1, 0))  # [B, S, input_dim], 左侧补 0
        
        # 差分通道投影
        diff_embeds = self.diff_proj(diff_x) * self.diff_scale
        
        # 多通道物理拼接 + LayerNorm
        hidden_states = self.layer_norm(inputs_embeds + diff_embeds)
        
        return hidden_states


# ============================================================================
# 创新点 3: Last-Token 精确池化 (Last-Token Pooling)
# ============================================================================

class LastTokenPooling(nn.Module):
    """
    Last-Token 精确池化
    
    核心改进:
    - 废除 mean pooling 和 cls token pooling
    - 根据 attention_mask 找到每条流水线真正截断处的最后一笔交易
    - 精确提取关键节点的隐状态, 彻底杜绝正常历史对欺诈信号的稀释
    
    这解决了欺诈预测中"近期交易比历史更重要"的问题。
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        # 可学习的查询向量 (用于增强池化效果)
        self.query = nn.Parameter(torch.randn(1, 1, hidden_dim))
        
    def forward(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            hidden_states: [B, S, H] 隐藏状态
            attention_mask: [B, S] 注意力掩码, 1=有效, 0=PAD
            
        Returns:
            torch.Tensor: [B, H] 池化后的表示
        """
        B, S, H = hidden_states.shape

        # 找到每条序列最后一个有效 token 的索引。
        # 序列使用 left-padding，不能用有效 token 数量减一来定位最后位置。
        mask_bool = attention_mask.bool()
        position_ids = torch.arange(S, device=hidden_states.device).unsqueeze(0).expand(B, -1)
        last_indices = position_ids.masked_fill(~mask_bool, 0).max(dim=1).values.long()

        # 批量索引
        batch_indices = torch.arange(B, device=hidden_states.device, dtype=torch.long)  # [B]

        # 精确提取最后一笔交易的隐状态
        pooled_output = hidden_states[batch_indices, last_indices, :]  # [B, H]
        
        # 可选: 与可学习查询做交叉注意力增强
        # query: [1, 1, H] -> [B, 1, H]
        query = self.query.expand(B, -1, -1)
        
        # 简单加权: (1 - α) * last_token + α * query_attended
        # 这里简化处理, 直接返回 last_token
        return pooled_output


# ============================================================================
# 创新点 3: 混合专家路由 (Hybrid Expert Routing)
# ============================================================================

class SharedExpert(nn.Module):
    """共享专家: 始终激活, 负责处理常态模式 (非典型欺诈)"""
    
    def __init__(self, hidden_dim: int, intermediate_dim: int, activation: str = 'gelu'):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.activation = ACT2FN[activation]
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))


class SparseExpert(nn.Module):
    """稀疏专家: 通过 Top-K 路由激活, 负责处理特定风险模式"""
    
    def __init__(self, hidden_dim: int, intermediate_dim: int, activation: str = 'gelu'):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False)
        self.activation = ACT2FN[activation]
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))


class HybridExpertRouter(nn.Module):
    """
    混合专家路由器
    
    核心改进:
    1. Shared Expert: 不参与路由, 强制经历所有 Token, 专门兜底非典型样本
    2. Sparse Experts: Top-K 路由, 处理特定风险模式
    3. 显式 PAD 掩码: 强制将 Padding Token 的权重归零, 不抢占专家 Capacity
    
    这解决了极端样本不平衡下, EC 路由将罕见欺诈 Token 丢弃的问题。
    """
    
    def __init__(
        self,
        hidden_dim: int,
        num_experts: int,
        top_k: int,
        shared_intermediate_dim: int,
        expert_intermediate_dim: int,
        router_temp: float = 2.0,
        expert_capacity_factor: float = 1.25,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.router_temp = router_temp
        self.expert_capacity_factor = expert_capacity_factor
        
        # Shared Expert (始终激活)
        self.shared_expert = SharedExpert(
            hidden_dim, shared_intermediate_dim
        )
        
        # Sparse Experts
        self.experts = nn.ModuleList([
            SparseExpert(hidden_dim, expert_intermediate_dim)
            for _ in range(num_experts)
        ])
        
        # 路由器网络
        self.gate = nn.Linear(hidden_dim, num_experts, bias=False)
        
        # Shared Expert 门控 (决定多少程度使用 shared)
        self.shared_gate = nn.Linear(hidden_dim, 1, bias=False)
        
        # 初始化路由器权重, 使初始路由接近均匀分布
        nn.init.normal_(self.gate.weight, mean=0, std=0.01)

    def set_temperature(self, temp: float):
        """动态设置路由器温度 (用于温度退火)"""
        self.router_temp = temp

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> tuple:
        """
        Args:
            hidden_states: [B, S, H] 隐藏状态
            attention_mask: [B, S] 注意力掩码, 1=有效, 0=PAD
            
        Returns:
            tuple: (output, router_logits, expert_counts)
                - output: [B, S, H] 输出
                - router_logits: [B*S, num_experts] 路由器 logits
                - expert_counts: [num_experts] 每个专家被选中的比例
        """
        B, S, H = hidden_states.shape
        hidden_flat = hidden_states.view(-1, H)  # [B*S, H]
        n_tokens = B * S
        if attention_mask is not None:
            valid_token_mask = attention_mask.reshape(-1).bool()
        else:
            valid_token_mask = torch.ones(n_tokens, device=hidden_states.device, dtype=torch.bool)
        n_valid_tokens = valid_token_mask.sum().clamp(min=1)
        
        # ---- 1. 计算路由器权重 (除以温度控制平滑度) ----
        router_logits = self.gate(hidden_flat) / self.router_temp  # [B*S, num_experts]
        
        # ---- 关键: 强制 PAD Token 的权重归零 ----
        if attention_mask is not None:
            # attention_mask: [B, S] -> [B*S, 1]
            mask_flat = attention_mask.view(-1, 1).float()
            # PAD 位置的 router_logits 设置为 -inf, softmax 后接近 0
            router_logits = router_logits * mask_flat + (1 - mask_flat) * (-1e9)
        
        routing_weights = F.softmax(router_logits, dim=-1)  # [B*S, num_experts]
        routing_weights = routing_weights * valid_token_mask.unsqueeze(-1).float()
        
        # ---- 2. Top-K 选择 ----
        top_k_weights, top_k_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        top_k_weights = top_k_weights * valid_token_mask.unsqueeze(-1).float()

        # ---- 2.5 Expert Capacity 限制 ----
        # 超出容量的 token 不进入 sparse expert；shared expert 仍会兜底这些 token。
        capacity = max(
            1,
            math.ceil(
                self.expert_capacity_factor
                * int(n_valid_tokens.item())
                * self.top_k
                / self.num_experts
            ),
        )
        dispatch_mask = torch.zeros_like(top_k_weights, dtype=torch.bool)
        for expert_id in range(self.num_experts):
            selected = (top_k_indices == expert_id) & valid_token_mask.unsqueeze(-1)
            selected_count = int(selected.sum().item())
            if selected_count == 0:
                continue
            if selected_count <= capacity:
                dispatch_mask = dispatch_mask | selected
                continue

            scores = top_k_weights.masked_fill(~selected, float('-inf')).reshape(-1)
            keep_positions = torch.topk(scores, k=capacity).indices
            keep_flat = torch.zeros_like(scores, dtype=torch.bool)
            keep_flat[keep_positions] = True
            dispatch_mask = dispatch_mask | keep_flat.view_as(top_k_weights)

        top_k_weights = top_k_weights * dispatch_mask.float()

        # 归一化 Top-K 权重；如果 sparse dispatch 全被容量限制丢弃，保留 0。
        top_k_weight_sum = top_k_weights.sum(dim=-1, keepdim=True)
        top_k_weights = torch.where(
            top_k_weight_sum > 0,
            top_k_weights / top_k_weight_sum.clamp(min=1e-10),
            top_k_weights,
        )
        
        # ---- 3. Shared Expert 输出 (始终参与) ----
        shared_output = self.shared_expert(hidden_flat)  # [B*S, H]
        shared_gate_value = torch.sigmoid(self.shared_gate(hidden_flat))  # [B*S, 1]
        
        # ---- 4. Sparse Expert 输出 (向量化计算) ----
        # 收集所有专家输出
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(hidden_flat))  # [B*S, H]
        expert_outputs = torch.stack(expert_outputs, dim=1)  # [B*S, num_experts, H]
        
        # 加权合并 Top-K 专家输出
        sparse_output = torch.zeros_like(shared_output)  # [B*S, H]

        for k in range(self.top_k):
            idx = top_k_indices[:, k]  # [B*S]
            prob = top_k_weights[:, k]  # [B*S]

            # gather: [B*S, num_experts, H] -> [B*S, H]
            # idx needs to be [B*S, 1, 1] to broadcast correctly for gather along dim=1
            idx_expanded = idx.unsqueeze(-1).unsqueeze(-1)  # [B*S, 1, 1]
            selected = expert_outputs.gather(
                dim=1,
                index=idx_expanded.expand(-1, 1, H)
            ).squeeze(1)  # [B*S, H]
            sparse_output = sparse_output + selected * prob.unsqueeze(-1)
        
        # ---- 5. 组合 Shared + Sparse ----
        # 组合系数由 shared_gate 学习
        combined_output = (
            shared_gate_value * shared_output + 
            (1 - shared_gate_value) * sparse_output
        )
        
        # ---- 6. 计算专家激活统计 (用于 L_aux) ----
        expert_counts = torch.zeros(self.num_experts, device=hidden_states.device)
        for k in range(self.top_k):
            idx = top_k_indices[:, k]
            for e in range(self.num_experts):
                expert_counts[e] += ((idx == e) & dispatch_mask[:, k]).sum().float()
        expert_counts = expert_counts / n_valid_tokens
        
        # 恢复形状
        output = combined_output.view(B, S, H)
        
        return output, router_logits, expert_counts


# ============================================================================
# 创新点 4: 时间衰减 Focal Loss (Time-Decay Focal Loss)
# ============================================================================

class TimeDecayFocalLoss(nn.Module):
    """
    时间衰减 Focal Loss
    
    核心改进:
    - 根据样本时间引入指数衰减因子 W_t = e^(-λ · ΔT)
    - 让模型重点去啃近期的硬骨头, 把陈旧数据当做背景泛化知识
    - 半衰期约 90 天 (λ = ln(2) / 90 ≈ 0.0077)
    
    数学公式:
    W_t = exp(-λ · ΔT)
    focal_weight = (1 - p_t)^γ
    loss = -α_t · W_t · focal_weight · log(p_t)
    """
    
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: float = 0.75,
        decay_lambda: float = 0.025,
        half_life_days: float = 28.0,
        use_huber: bool = True,
        huber_delta: float = 1.0,
    ):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.decay_lambda = decay_lambda
        self.half_life_days = half_life_days
        self.use_huber = use_huber
        self.huber_delta = huber_delta
        
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        time_deltas: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Args:
            predictions: [B] 预测概率 (0-1)
            targets: [B] 真实标签 (0或1)
            time_deltas: [B] 样本时间距离训练截止时间的天数 (可选项)
            
        Returns:
            torch.Tensor: 损失值
        """
        # 计算 p_t (用于 focal weight)
        # predictions 是欺诈概率, targets 是真实标签
        # 当 target=1 时, p_t = prediction; 当 target=0 时, p_t = 1 - prediction
        p_t = torch.where(
            targets == 1,
            predictions,
            1 - predictions
        )
        
        # Focal weight: (1 - p_t)^γ
        focal_weight = (1 - p_t).pow(self.gamma)
        
        # ---- 时间衰减因子 W_t ----
        if time_deltas is not None:
            # W_t = exp(-λ · ΔT)
            time_decay = torch.exp(-self.decay_lambda * time_deltas.to(predictions.device))
            time_decay = torch.clamp(time_decay, min=0.1, max=1.0)  # 限制范围
        else:
            time_decay = torch.ones_like(predictions)
        
        # ---- 类别权重 α ----
        alpha_t = torch.where(
            targets == 1,
            torch.tensor(self.alpha, device=predictions.device),
            torch.tensor(1 - self.alpha, device=predictions.device)
        )
        
        # ---- 计算损失 ----
        if self.use_huber:
            # 使用 Huber 损失, 对异常值更鲁棒
            diff = torch.abs(predictions - targets)
            base_loss = torch.where(
                diff < self.huber_delta,
                0.5 * diff.pow(2),
                self.huber_delta * (diff - 0.5 * self.huber_delta)
            )
        else:
            # 使用 BCE
            base_loss = F.binary_cross_entropy(
                predictions, targets, reduction='none'
            )
        
        # 组合: α_t · W_t · focal_weight · base_loss
        loss = alpha_t * time_decay * focal_weight * base_loss
        
        return loss.mean()


class AuxLoadBalanceLoss(nn.Module):
    """辅助负载平衡损失: 防止路由崩塌"""

    def __init__(self, num_experts: int, alpha: float = 0.5, monopoly_threshold: float = 0.5, monopoly_penalty: float = 10.0):
        super().__init__()
        self.num_experts = num_experts
        self.alpha = alpha
        self.monopoly_threshold = monopoly_threshold
        self.monopoly_penalty = monopoly_penalty

    def forward(
        self,
        expert_counts: torch.Tensor,
        router_probs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            expert_counts: [num_experts] 每个专家被选中的比例
            router_probs: [B*S, num_experts] 路由概率
        """
        # 1. 路由概率熵 (鼓励均匀路由)
        entropy = -(router_probs * torch.log(router_probs + 1e-10)).sum(dim=-1).mean()
        entropy_loss = math.log(self.num_experts) - entropy

        # 2. 负载均衡: 鼓励均匀分布
        load_target = expert_counts.sum().detach().clamp(min=1e-6) / self.num_experts
        load_imbalance = ((expert_counts - load_target).pow(2)).sum()

        # 3. 垄断惩罚: 惩罚超过阈值的专家
        monopoly_penalty = torch.zeros_like(expert_counts)
        for i, ec in enumerate(expert_counts):
            if ec > self.monopoly_threshold:
                excess = ec - self.monopoly_threshold
                monopoly_penalty[i] = (excess ** 2) * self.monopoly_penalty
        total_monopoly_penalty = monopoly_penalty.sum()

        # 4. 最大概率惩罚 (新增!): 直接惩罚最大的路由概率
        # max_prob = max(router_probs) 应该接近 1/num_experts
        prob_target = 1.0 / self.num_experts
        max_prob_penalty = (router_probs.max(dim=-1)[0].mean() - prob_target).clamp(min=0) * 5.0

        # 综合损失
        return self.alpha * (entropy_loss + load_imbalance) + total_monopoly_penalty + max_prob_penalty


# ============================================================================
# 完整模型: TimeMoEAntiFraudV2
# ============================================================================

class TimeMoEAntiFraudV2(nn.Module):
    """
    Time-MoE Anti-Fraud V2: 全栈升级版反诈模型
    
    整合四大创新:
    1. 特征防腐嵌入层 (Anti-Corrosion)
    2. 因果时序差分 Backbone
    3. 混合专家路由 (Shared + Sparse)
    4. Last-Token 精确池化
    """
    
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        
        # 1. 因果时序差分嵌入层
        self.embedding = CausalTemporalDiffEmbedding(
            input_dim=config['input_dim'],
            hidden_dim=config['hidden_dim'],
        )
        
        # 2. 位置编码 (RoPE)
        self.rotary_emb = TimeMoeRotaryEmbedding(
            dim=config['hidden_dim'] // config['num_heads'],
            max_position_embeddings=config['max_seq_len'],
        )
        
        # 3. Transformer 编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config['hidden_dim'],
            nhead=config['num_heads'],
            dim_feedforward=config['hidden_dim'] * 2,
            dropout=config['dropout'],
            batch_first=True,
            activation='gelu',
            norm_first=True,  # Pre-LN 稳定训练
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config['num_layers'],
        )
        
        # 4. 混合专家路由层
        self.moe_router = HybridExpertRouter(
            hidden_dim=config['hidden_dim'],
            num_experts=config['num_experts'],
            top_k=config['top_k'],
            shared_intermediate_dim=config['shared_dim_ff'],
            expert_intermediate_dim=config['expert_dim_ff'],
            router_temp=config['router_temp'],
            expert_capacity_factor=config['expert_capacity_factor'],
        )
        
        # 5. Last-Token 池化
        self.pooler = LastTokenPooling(config['hidden_dim'])
        
        # 6. 分类头
        self.classifier = nn.Sequential(
            nn.Linear(config['hidden_dim'], config['hidden_dim'] // 2),
            nn.GELU(),
            nn.Dropout(config['dropout']),
            nn.Linear(config['hidden_dim'] // 2, 1),
        )
        
        # 初始化
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                
    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor = None,
        return_expert_stats: bool = False,
    ) -> tuple:
        """
        Args:
            x: [B, S, input_dim] 输入特征
            attention_mask: [B, S] 注意力掩码, 1=有效, 0=PAD
            return_expert_stats: 是否返回专家统计
            
        Returns:
            tuple: (output, router_logits, expert_counts) 或 (output,)
        """
        # 1. 因果时序差分嵌入
        hidden_states = self.embedding(x)  # [B, S, H]

        # 2. Transformer 编码
        # 构建 causal mask (2D [S, S] 广播到所有 batch)
        B, S, H = hidden_states.shape
        if attention_mask is not None:
            # 创建 causal mask [S, S]
            causal_mask = torch.triu(
                torch.ones(S, S, device=hidden_states.device, dtype=torch.bool),
                diagonal=1
            )
            # PAD 位置 mask (1=有效, 0=PAD)
            # attention_mask: [B, S], 1=有效, 0=PAD
            # 找出 padding 的位置并 mask 掉
            pad_mask = attention_mask == 0  # True=需要 mask, [B, S]

            hidden_states = self.transformer(
                hidden_states,
                mask=causal_mask,
                src_key_padding_mask=pad_mask,
            )
        else:
            hidden_states = self.transformer(hidden_states)
        
        # 3. 混合专家路由
        moe_output, router_logits, expert_counts = self.moe_router(
            hidden_states,
            attention_mask,
        )
        
        # 4. Last-Token 池化
        if attention_mask is None:
            attention_mask = torch.ones(B, S, device=hidden_states.device)
        pooled = self.pooler(moe_output, attention_mask)  # [B, H]
        
        # 5. 分类
        logits = self.classifier(pooled)  # [B, 1]
        output = torch.sigmoid(logits).squeeze(-1)  # [B]
        
        if return_expert_stats:
            return output, router_logits, expert_counts
        return output


# ============================================================================
# RoPE 实现 (复用 Time-MoE)
# ============================================================================

class TimeMoeRotaryEmbedding(torch.nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float().to(device or 'cpu') / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(
            seq_len=max_position_embeddings, device=self.inv_freq.device, dtype=torch.get_default_dtype()
        )

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=torch.int64).type_as(self.inv_freq)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len is None:
            seq_len = self.max_seq_len_cached
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    """Applies Rotary Position Embedding."""
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# 需要从 transformers 导入 ACT2FN
from transformers.activations import ACT2FN


# ============================================================================
# 数据加载与处理
# ============================================================================

class AntiFraudDataset(Dataset):
    """
    反诈数据集
    
    支持两种模式:
    1. 防腐特征模式: 直接加载预处理好的防腐特征
    2. 原始特征模式: 实时计算防腐特征
    """
    
    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        time_deltas: np.ndarray = None,
        seq_len: int = 25,
        padding_value: float = 0.0,
    ):
        """
        Args:
            features: [N, seq_len, feature_dim] 特征序列
            labels: [N] 标签
            time_deltas: [N] 时间衰减天数 (可选)
            seq_len: 序列长度
            padding_value: PAD 填充值
        """
        self.features = features
        self.labels = labels
        self.time_deltas = time_deltas
        self.seq_len = seq_len
        self.padding_value = padding_value
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = self.features[idx]  # [seq_len, feature_dim]
        label = self.labels[idx]
        
        # 转换为 tensor
        feature = torch.tensor(feature, dtype=torch.float32)
        label = torch.tensor(label, dtype=torch.float32)
        
        # 创建 attention mask (有效位置=1, PAD=0)。
        # 预处理使用 left-padding，因此有效 token 位于序列右侧。
        attention_mask = (~torch.all(feature == self.padding_value, dim=-1)).float()
        
        # 时间衰减
        if self.time_deltas is not None:
            time_delta = torch.tensor(self.time_deltas[idx], dtype=torch.float32)
        else:
            time_delta = torch.zeros(1, dtype=torch.float32)
            
        return feature, attention_mask, label, time_delta


def load_data(data_dir: str, timestamp: str = None):
    """加载预处理数据"""
    if timestamp is None:
        files = os.listdir(data_dir)
        timestamps = [f.split('_')[-1].replace('.npy', '') for f in files if f.startswith('X_train')]
        timestamps = sorted(set(timestamps))
        timestamp = timestamps[-1] if timestamps else None
    
    if timestamp:
        X_train = np.load(os.path.join(data_dir, f'X_train_{timestamp}.npy'))
        X_test = np.load(os.path.join(data_dir, f'X_test_{timestamp}.npy'))
        y_train = np.load(os.path.join(data_dir, f'y_train_{timestamp}.npy'))
        y_test = np.load(os.path.join(data_dir, f'y_test_{timestamp}.npy'))
        
        # 尝试加载时间衰减信息
        time_delta_train_path = os.path.join(data_dir, f'time_delta_train_{timestamp}.npy')
        time_delta_test_path = os.path.join(data_dir, f'time_delta_test_{timestamp}.npy')
        
        time_delta_train = np.load(time_delta_train_path) if os.path.exists(time_delta_train_path) else None
        time_delta_test = np.load(time_delta_test_path) if os.path.exists(time_delta_test_path) else None
        
        metadata_path = os.path.join(data_dir, f'metadata_{timestamp}.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        # 兼容无时间戳格式
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
        time_delta_train = None
        time_delta_test = None
        metadata = {'n_features': X_train.shape[-1], 'seq_len': X_train.shape[1]}
    
    return X_train, X_test, y_train, y_test, time_delta_train, time_delta_test, metadata, timestamp


def create_anti_corrosion_features(raw_features: np.ndarray, config: dict) -> np.ndarray:
    """
    创建防腐特征 (如果输入已经是防腐特征, 则直接返回)
    """
    feature_eng = AntiCorrosionFeatureEngineering(
        history_days=config.get('history_days', 28)
    )
    
    # 检查是否已经是防腐特征 (通过维度判断)
    n_samples = raw_features.shape[0]
    seq_len = raw_features.shape[1]
    n_features = raw_features.shape[2]
    
    # 如果特征维度是 13, 说明是原始特征, 需要转换
    if n_features == 13:
        anti_features = []
        for i in range(n_samples):
            seq = raw_features[i]  # [seq_len, 13]
            # 使用前 28 天的数据作为历史基线
            baseline_stats = feature_eng.compute_baseline_stats(seq)
            anti_seq = feature_eng.transform(seq, baseline_stats)
            anti_features.append(anti_seq)
        return np.array(anti_features, dtype=np.float32)
    
    # 已经是防腐特征
    return raw_features


# ============================================================================
# 训练与评估
# ============================================================================

def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_metrics(preds: np.ndarray, labels: np.ndarray) -> dict:
    """计算评估指标"""
    # AUC
    try:
        auc = roc_auc_score(labels, preds)
    except:
        auc = 0.5
    
    # AP (Average Precision)
    try:
        ap = average_precision_score(labels, preds)
    except:
        ap = 0.0
    
    # KS
    sorted_indices = np.argsort(preds)[::-1]
    sorted_labels = labels[sorted_indices]
    cum_pos = np.cumsum(sorted_labels)
    cum_neg = np.cumsum(1 - sorted_labels)
    total_pos = cum_pos[-1] + 1e-10
    total_neg = cum_neg[-1] + 1e-10
    tpr = cum_pos / total_pos
    fpr = cum_neg / total_neg
    ks = np.max(np.abs(tpr - fpr))
    
    # TPR @ 1% FPR
    fpr_threshold = 0.01
    idx = np.where(fpr >= fpr_threshold)[0]
    tpr_at_fpr1 = tpr[idx[0]] if len(idx) > 0 else 0.0
    
    # TPR @ 5% FPR
    fpr_threshold = 0.05
    idx = np.where(fpr >= fpr_threshold)[0]
    tpr_at_fpr5 = tpr[idx[0]] if len(idx) > 0 else 0.0
    
    # 预测分布
    pred_mean = preds.mean()
    pred_std = preds.std()
    pred_max = preds.max()
    
    return {
        'auc': float(auc),
        'ap': float(ap),
        'ks': float(ks),
        'tpr_at_fpr1': float(tpr_at_fpr1),
        'tpr_at_fpr5': float(tpr_at_fpr5),
        'pred_mean': float(pred_mean),
        'pred_std': float(pred_std),
        'pred_max': float(pred_max),
    }


def train_epoch(
    model,
    dataloader,
    optimizer,
    scheduler,
    loss_fn,
    aux_loss_fn,
    device,
    config,
    scaler=None,
    epoch: int = 0,
) -> dict:
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    total_main_loss = 0
    total_aux_loss = 0
    n_samples = 0
    
    for batch_idx, (features, attention_mask, labels, time_deltas) in enumerate(dataloader):
        features = features.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        time_deltas = time_deltas.to(device)
        
        optimizer.zero_grad()
        
        if scaler is not None:
            with autocast():
                output, router_logits, expert_counts = model(
                    features, attention_mask, return_expert_stats=True
                )
                loss_main = loss_fn(output, labels, time_deltas)
                valid_router_logits = router_logits[attention_mask.reshape(-1).bool()]
                loss_aux = aux_loss_fn(
                    expert_counts,
                    F.softmax(valid_router_logits, dim=-1)
                )
                loss = loss_main + config.get('l_aux_weight', 0.1) * loss_aux
                
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('gradient_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
        else:
            output, router_logits, expert_counts = model(
                features, attention_mask, return_expert_stats=True
            )
            loss_main = loss_fn(output, labels, time_deltas)
            valid_router_logits = router_logits[attention_mask.reshape(-1).bool()]
            loss_aux = aux_loss_fn(
                expert_counts,
                F.softmax(valid_router_logits, dim=-1)
            )
            loss = loss_main + config.get('l_aux_weight', 0.1) * loss_aux
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.get('gradient_clip', 1.0))
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
        
        total_loss += loss.item() * len(labels)
        total_main_loss += loss_main.item() * len(labels)
        total_aux_loss += loss_aux.item() * len(labels)
        n_samples += len(labels)
        
        if batch_idx % config.get('log_interval', 50) == 0:
            expert_str = ','.join([f'E{i}={ec.item():.3f}' for i, ec in enumerate(expert_counts)])
            print(f"  Batch {batch_idx}: loss={loss.item():.4f}, main={loss_main.item():.4f}, aux={loss_aux.item():.4f} | [{expert_str}]")
    
    return {
        'loss': total_loss / n_samples,
        'main_loss': total_main_loss / n_samples,
        'aux_loss': total_aux_loss / n_samples,
    }


def evaluate(model, dataloader, loss_fn, device) -> dict:
    """评估模型"""
    model.eval()
    all_preds = []
    all_labels = []
    total_loss = 0
    n_samples = 0
    
    with torch.no_grad():
        for features, attention_mask, labels, time_deltas in dataloader:
            features = features.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            time_deltas = time_deltas.to(device)
            
            output = model(features, attention_mask)
            loss = loss_fn(output, labels, time_deltas)
            
            total_loss += loss.item() * len(labels)
            n_samples += len(labels)
            
            all_preds.append(output.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    
    metrics = compute_metrics(all_preds, all_labels)
    metrics['loss'] = total_loss / n_samples
    
    return metrics


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Time-MoE Anti-Fraud V2: 全栈升级版反诈模型'
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='/Users/matt/Exp/outputs/ieee_preprocessed',
        help='预处理数据目录',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/Users/matt/Exp/outputs/timemoe_antifraud_v2',
        help='输出目录',
    )
    parser.add_argument(
        '--timestamp',
        type=str,
        default=None,
        help='数据时间戳 (None=自动选择最新)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='随机种子',
    )
    parser.add_argument(
        '--gpu',
        type=int,
        default=0,
        help='GPU ID',
    )
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='恢复检查点路径',
    )
    parser.add_argument(
        '--seq_len',
        type=int,
        default=25,
        help='序列长度',
    )
    parser.add_argument(
        '--num_experts',
        type=int,
        default=8,
        help='稀疏专家数量',
    )
    parser.add_argument(
        '--half_life_days',
        type=float,
        default=28.0,
        help='时间衰减半衰期 (天)',
    )
    parser.add_argument(
        '--expert_capacity_factor',
        type=float,
        default=1.25,
        help='每个专家的相对容量系数',
    )
    parser.add_argument(
        '--top_k_switch_epoch',
        type=int,
        default=20,
        help='动态 Top-K 切换轮次: 该 epoch 之前使用 before, 之后使用 after',
    )
    parser.add_argument(
        '--top_k_before_switch',
        type=int,
        default=2,
        help='Top-K 切换前的探索路由宽度',
    )
    parser.add_argument(
        '--top_k_after_switch',
        type=int,
        default=1,
        help='Top-K 切换后的收敛路由宽度',
    )
    parser.add_argument(
        '--router_temp_warmup_epochs',
        type=int,
        default=10,
        help='路由温度保持高温的轮数',
    )
    parser.add_argument(
        '--router_temp_cooldown_epochs',
        type=int,
        default=30,
        help='路由温度从高温退火到低温的结束轮次',
    )
    parser.add_argument(
        '--router_temp_high',
        type=float,
        default=2.0,
        help='路由器退火高温',
    )
    parser.add_argument(
        '--router_temp_low',
        type=float,
        default=0.5,
        help='路由器退火低温下限',
    )
    parser.add_argument(
        '--epochs',
        type=int,
        default=TRAIN_CONFIG['epochs'],
        help='训练轮数',
    )
    parser.add_argument(
        '--early_stopping_patience',
        type=int,
        default=TRAIN_CONFIG['early_stopping_patience'],
        help='早停 patience',
    )
    parser.add_argument(
        '--focal_alpha',
        type=float,
        default=LOSS_CONFIG['focal_alpha'],
        help='Focal loss 正类权重 alpha',
    )
    parser.add_argument(
        '--focal_gamma',
        type=float,
        default=LOSS_CONFIG['focal_gamma'],
        help='Focal loss 难样本聚焦 gamma',
    )
    parser.add_argument(
        '--l_aux_weight',
        type=float,
        default=LOSS_CONFIG['l_aux_weight'],
        help='MoE 辅助负载均衡损失权重',
    )
    parser.add_argument(
        '--best_metric',
        type=str,
        default=TRAIN_CONFIG['best_metric'],
        choices=['auc', 'ap', 'ks', 'tpr_at_fpr1'],
        help='用于 best_model.pt 和早停的主指标',
    )
    
    args = parser.parse_args()
    
    # 设置
    set_seed(args.seed)
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    print(f"时间衰减半衰期: {args.half_life_days} 天")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 加载数据
    print("\n加载数据...")
    X_train, X_test, y_train, y_test, time_delta_train, time_delta_test, metadata, ts = load_data(
        args.data_dir, args.timestamp
    )
    
    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")
    print(f"特征维度: {metadata.get('n_features', X_train.shape[-1])}")
    print(f"序列长度: {metadata.get('seq_len', X_train.shape[1])}")
    
    fraud_rate_train = y_train.mean()
    fraud_rate_test = y_test.mean()
    print(f"欺诈率: train={fraud_rate_train:.4f}, test={fraud_rate_test:.4f}")
    
    # 特征维度
    n_features = metadata.get('n_features', X_train.shape[-1])
    seq_len = args.seq_len or metadata.get('seq_len', X_train.shape[1])
    
    # 创建数据加载器
    train_dataset = AntiFraudDataset(
        X_train, y_train, time_delta_train, seq_len=seq_len
    )
    test_dataset = AntiFraudDataset(
        X_test, y_test, time_delta_test, seq_len=seq_len
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=TRAIN_CONFIG['batch_size'],
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    
    print(f"训练批次数: {len(train_loader)}, 测试批次数: {len(test_loader)}")
    
    # 更新配置
    MODEL_CONFIG['input_dim'] = n_features
    MODEL_CONFIG['num_experts'] = args.num_experts
    MODEL_CONFIG['expert_capacity_factor'] = args.expert_capacity_factor
    TRAIN_CONFIG['epochs'] = args.epochs
    TRAIN_CONFIG['early_stopping_patience'] = args.early_stopping_patience
    TRAIN_CONFIG['best_metric'] = args.best_metric
    LOSS_CONFIG['focal_alpha'] = args.focal_alpha
    LOSS_CONFIG['focal_gamma'] = args.focal_gamma
    LOSS_CONFIG['l_aux_weight'] = args.l_aux_weight
    LOSS_CONFIG['half_life_days'] = args.half_life_days
    LOSS_CONFIG['decay_lambda'] = math.log(2) / args.half_life_days
    TRAIN_CONFIG['top_k_switch_epoch'] = args.top_k_switch_epoch
    TRAIN_CONFIG['top_k_before_switch'] = min(args.top_k_before_switch, args.num_experts)
    TRAIN_CONFIG['top_k_after_switch'] = min(args.top_k_after_switch, args.num_experts)
    TRAIN_CONFIG['router_temp_warmup_epochs'] = args.router_temp_warmup_epochs
    TRAIN_CONFIG['router_temp_cooldown_epochs'] = max(
        args.router_temp_cooldown_epochs,
        args.router_temp_warmup_epochs + 1,
    )
    TRAIN_CONFIG['router_temp_high'] = args.router_temp_high
    TRAIN_CONFIG['router_temp_low'] = args.router_temp_low
    MODEL_CONFIG['top_k'] = TRAIN_CONFIG['top_k_before_switch']
    
    # 创建模型
    print("\n初始化模型...")
    print(f"模型配置: {MODEL_CONFIG}")
    model = TimeMoEAntiFraudV2(MODEL_CONFIG).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}, 可训练: {trainable_params:,}")
    
    # 损失函数
    loss_fn = TimeDecayFocalLoss(
        gamma=LOSS_CONFIG['focal_gamma'],
        alpha=LOSS_CONFIG['focal_alpha'],
        decay_lambda=LOSS_CONFIG['decay_lambda'],
        half_life_days=LOSS_CONFIG['half_life_days'],
        use_huber=True,
        huber_delta=LOSS_CONFIG['huber_delta'],
    ).to(device)
    
    aux_loss_fn = AuxLoadBalanceLoss(
        num_experts=MODEL_CONFIG['num_experts'],
        alpha=0.5,
        monopoly_threshold=0.5,       # 降低阈值至50%
        monopoly_penalty=10.0,          # 大幅增强垄断惩罚
    ).to(device)
    
    # 优化器
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
    )
    
    # 学习率调度器 (cosine with warmup)
    total_steps = len(train_loader) * TRAIN_CONFIG['epochs']
    warmup_steps = int(total_steps * TRAIN_CONFIG['warmup_ratio'])
    
    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        else:
            progress = (step - warmup_steps) / (total_steps - warmup_steps)
            return max(
                TRAIN_CONFIG['min_lr'] / TRAIN_CONFIG['learning_rate'],
                0.5 * (1 + math.cos(math.pi * progress)),
            )
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # 混合精度
    scaler = GradScaler() if device.type == 'cuda' else None
    
    # 恢复检查点
    start_epoch = 0
    tracked_best_metrics = ['auc', 'ap', 'ks', 'tpr_at_fpr1']
    best_scores = {metric: float('-inf') for metric in tracked_best_metrics}
    patience_counter = 0
    
    if args.resume and os.path.exists(args.resume):
        print(f"恢复检查点: {args.resume}")
        checkpoint = torch.load(args.resume)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch'] + 1
        best_scores.update(checkpoint.get('best_scores', {}))
        if 'best_auc' in checkpoint:
            best_scores['auc'] = max(best_scores['auc'], checkpoint['best_auc'])
    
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

        # ---- 温度退火 (Temperature Annealing) ----
        warmup_epochs = TRAIN_CONFIG['router_temp_warmup_epochs']
        cooldown_epochs = TRAIN_CONFIG['router_temp_cooldown_epochs']
        temp_high = TRAIN_CONFIG['router_temp_high']
        temp_low = TRAIN_CONFIG['router_temp_low']

        if epoch < warmup_epochs:
            current_temp = temp_high
        elif epoch < cooldown_epochs:
            progress = (epoch - warmup_epochs) / (cooldown_epochs - warmup_epochs)
            current_temp = temp_high - (temp_high - temp_low) * progress
        else:
            current_temp = temp_low

        # ---- 动态 Top-K 切换 ----
        # 默认延续旧策略: Epoch 1-20 用 Top-2 探索, Epoch 21+ 用 Top-1 收敛。
        # 参数化后可直接验证延后切换是否减少 TopK=1 阶段的 AUC 震荡。
        switch_epoch = TRAIN_CONFIG['top_k_switch_epoch']
        if epoch < switch_epoch:
            current_top_k = TRAIN_CONFIG['top_k_before_switch']
        else:
            current_top_k = TRAIN_CONFIG['top_k_after_switch']

        # 动态更新路由器参数
        if hasattr(model, 'moe_router'):
            model.moe_router.set_temperature(current_temp)
            model.moe_router.top_k = current_top_k

        # 训练
        train_metrics = train_epoch(
            model, train_loader, optimizer, scheduler, loss_fn, aux_loss_fn,
            device, TRAIN_CONFIG, scaler, epoch
        )
        current_lr = scheduler.get_last_lr()[0]
        
        # 评估
        if (epoch + 1) % TRAIN_CONFIG['eval_interval'] == 0:
            test_metrics = evaluate(model, test_loader, loss_fn, device)
            test_metrics['epoch'] = epoch + 1
            test_metrics['train_loss'] = train_metrics['loss']
            test_metrics['lr'] = current_lr
            
            print(
                f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
                f"train_loss={train_metrics['loss']:.4f}, "
                f"test_loss={test_metrics['loss']:.4f}, "
                f"AUC={test_metrics['auc']:.4f}, "
                f"AP={test_metrics['ap']:.4f}, "
                f"KS={test_metrics['ks']:.4f}, "
                f"TPR@1%FPR={test_metrics['tpr_at_fpr1']:.4f}, "
                f"lr={current_lr:.6f}, "
                f"T={current_temp:.2f}, "
                f"TopK={current_top_k}, "
                f"time={time.time()-epoch_start:.1f}s"
            )
            
            results['train_metrics'].append({
                'epoch': epoch + 1,
                **train_metrics,
            })
            results['test_metrics'].append(test_metrics)
            results['lr_history'].append(current_lr)
            
            # 多指标 checkpoint: AUC/AP/KS/TPR@1%FPR 各自保存，主指标控制 best_model.pt 和早停。
            improved_metrics = []
            for metric_name in tracked_best_metrics:
                metric_value = test_metrics[metric_name]
                if metric_value > best_scores[metric_name]:
                    best_scores[metric_name] = metric_value
                    improved_metrics.append(metric_name)

                    checkpoint_path = os.path.join(args.output_dir, f'best_model_{metric_name}.pt')
                    tmp_checkpoint_path = checkpoint_path + '.tmp'
                    torch.save({
                        'epoch': epoch,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'best_scores': best_scores,
                        'primary_metric': TRAIN_CONFIG['best_metric'],
                        'metrics': test_metrics,
                        'config': {
                            'model': MODEL_CONFIG,
                            'train': TRAIN_CONFIG,
                            'loss': LOSS_CONFIG,
                        },
                    }, tmp_checkpoint_path)
                    os.replace(tmp_checkpoint_path, checkpoint_path)
                    print(
                        f"  保存最佳 {metric_name}: "
                        f"{metric_value:.4f}, path={checkpoint_path}"
                    )

            if TRAIN_CONFIG['best_metric'] in improved_metrics:
                patience_counter = 0

                primary_checkpoint_path = os.path.join(
                    args.output_dir,
                    f"best_model_{TRAIN_CONFIG['best_metric']}.pt",
                )
                checkpoint_path = os.path.join(args.output_dir, 'best_model.pt')
                tmp_checkpoint_path = checkpoint_path + '.tmp'
                with open(primary_checkpoint_path, 'rb') as src, open(tmp_checkpoint_path, 'wb') as dst:
                    dst.write(src.read())
                os.replace(tmp_checkpoint_path, checkpoint_path)
            else:
                patience_counter += 1
                if patience_counter >= TRAIN_CONFIG['early_stopping_patience']:
                    print(f"早停: {patience_counter} epochs 无提升")
                    break
        else:
            print(
                f"Epoch {epoch+1}/{TRAIN_CONFIG['epochs']}: "
                f"train_loss={train_metrics['loss']:.4f}, "
                f"lr={current_lr:.6f}, "
                f"time={time.time()-epoch_start:.1f}s"
            )
    
    # 保存最终结果
    output_file = os.path.join(args.output_dir, f'training_results_{ts}.json')
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    print(f"\n✅ 训练完成!")
    print("最佳指标: " + ", ".join(
        f"{name}={score:.4f}" for name, score in best_scores.items()
    ))
    print(f"结果文件: {output_file}")


if __name__ == '__main__':
    main()
