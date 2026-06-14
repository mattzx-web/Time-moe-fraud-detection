#!/usr/bin/env python3
"""
防腐特征预处理脚本
====================================
将原始交易数据转换为防腐特征，并计算时间衰减权重。

核心功能:
1. 防腐特征工程: 用相对动态统计替代绝对值特征
2. 时间衰减权重: 计算每个样本的时间衰减因子 W_t = e^(-λ·ΔT)
3. OOT 划分: 按时间顺序划分训练/测试集 (模拟真实部署)
"""

import os
import sys
import json
import argparse
from datetime import datetime, timedelta
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================================
# 防腐特征工程
# ============================================================================

class AntiCorrosionFeatureEngineering:
    """
    特征防腐: 将绝对值特征转换为相对动态统计特征
    
    核心思想: 黑产明年更换了全新的绝对金额和作案频率,
    但"相对日常行为的异动突兀感"在数学结构上完全同分布。
    """
    
    def __init__(
        self,
        history_days: int = 28,
        epsilon: float = 1e-6,
        n_baseline_transactions: int = 5,
    ):
        self.history_days = history_days
        self.epsilon = epsilon
        self.n_baseline_transactions = n_baseline_transactions
        
    def compute_baseline_stats(self, transaction_sequence: np.ndarray) -> dict:
        """从历史交易序列计算基线统计量"""
        if len(transaction_sequence) < 2:
            return {
                'amount_mean': transaction_sequence[:, 0].mean() if len(transaction_sequence) > 0 else 0,
                'amount_std': transaction_sequence[:, 0].std() if len(transaction_sequence) > 0 else 1,
                'time_diff_mean': transaction_sequence[:, 1].mean() if len(transaction_sequence) > 0 else 3600,
                'freq_per_day': len(transaction_sequence) / max(1, self.history_days),
                'balance_mean': transaction_sequence[:, 4].mean() if transaction_sequence.shape[1] > 4 else 0,
                'balance_std': transaction_sequence[:, 4].std() if transaction_sequence.shape[1] > 4 else 1,
            }
        
        amounts = transaction_sequence[:, 0]
        time_diffs = transaction_sequence[:, 1]
        
        return {
            'amount_mean': amounts.mean(),
            'amount_std': amounts.std() + self.epsilon,
            'time_diff_mean': time_diffs.mean() + self.epsilon,
            'freq_per_day': len(transaction_sequence) / max(1, self.history_days),
            'balance_mean': transaction_sequence[:, 4].mean() if transaction_sequence.shape[1] > 4 else 0,
            'balance_std': transaction_sequence[:, 4].std() + self.epsilon if transaction_sequence.shape[1] > 4 else 1,
        }
    
    def transform_sequence(
        self,
        transaction_sequence: np.ndarray,
        baseline_stats: dict = None,
    ) -> np.ndarray:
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
            history = transaction_sequence[:t+1]
            
            amount = current[0]
            time_diff = current[1]
            cashnote = current[2]
            drcrf = current[3]
            balance = current[4] if len(current) > 4 else 0
            is_common = current[5] if len(current) > 5 else 1.0
            
            # ---- 核心防腐特征 ----
            
            # 1. 金额偏离度 (核心!)
            norm_amount = (amount - baseline_stats['amount_mean']) / baseline_stats['amount_std']
            
            # 2. 余额偏离度
            norm_balance = (balance - baseline_stats['balance_mean']) / baseline_stats['balance_std']
            
            # 3. 交易频次偏离度
            freq_deviation = time_diff / baseline_stats['time_diff_mean']
            freq_deviation = np.clip(freq_deviation, 0.1, 10.0)
            freq_deviation = np.log(freq_deviation + 1)
            
            # 4. 金额趋势: 短期均值 vs 长期均值
            short_window = min(5, len(history))
            short_mean = history[-short_window:, 0].mean()
            amount_trend = (short_mean - baseline_stats['amount_mean']) / baseline_stats['amount_std']
            
            # 5. 加速度: 连续金额的变化率
            if t > 0:
                prev_amount = transaction_sequence[t-1][0]
                amount_delta = amount - prev_amount
                amount_accel = amount_delta / (baseline_stats['amount_std'] + self.epsilon)
            else:
                amount_accel = 0.0
            
            # 6. 瞬时金额 (对数标准化)
            amt_log = np.log1p(np.clip(amount, 0, 1e6)) / 15.0  # 归一化
            
            # 7. 时间相对位置 (周期性编码)
            time_cumsum = transaction_sequence[:t+1, 1].sum() if t > 0 else 0
            hour_of_day = (time_cumsum % 86400) / 86400
            hour_sin = np.sin(2 * np.pi * hour_of_day)
            hour_cos = np.cos(2 * np.pi * hour_of_day)
            
            # 8. 是否首次出现大额
            is_large_amount = 1.0 if amount > baseline_stats['amount_mean'] + 2 * baseline_stats['amount_std'] else 0.0
            
            # 9. 交易类型编码 (保持原始)
            # 10. 借贷方向编码 (保持原始)
            # 11. 对数时间间隔
            log_time_diff = np.log1p(time_diff / 3600)
            
            feat = [
                norm_amount,
                norm_balance,
                freq_deviation,
                amount_trend,
                amount_accel,
                amt_log,
                hour_sin,
                hour_cos,
                is_large_amount,
                is_common,
                cashnote,
                drcrf,
                log_time_diff,
            ]
            
            anti_features.append(feat)
        
        return np.array(anti_features, dtype=np.float32)


def compute_time_decay_weights(
    labels: np.ndarray,
    time_deltas: np.ndarray,
    decay_lambda: float = 0.025,
    min_weight: float = 0.1,
) -> np.ndarray:
    """
    计算时间衰减权重
    
    W_t = exp(-λ · ΔT)
    
    Args:
        labels: 标签
        time_deltas: 时间衰减天数 (样本时间距离训练截止时间的天数)
        decay_lambda: 衰减系数
        min_weight: 最小权重
        
    Returns:
        np.ndarray: 权重数组
    """
    weights = np.exp(-decay_lambda * time_deltas)
    weights = np.clip(weights, min_weight, 1.0)
    
    # 欺诈样本权重加倍 (更关注近期欺诈)
    fraud_mask = labels == 1
    weights[fraud_mask] *= 2.0
    
    return weights


def load_ieee_data(data_dir: str) -> tuple:
    """加载 IEEE Fraud 数据"""
    print("加载 IEEE 数据...")
    
    # 加载交易数据
    train_trans = pd.read_pickle(os.path.join(data_dir, 'train_transaction.pkl'))
    test_trans = pd.read_pickle(os.path.join(data_dir, 'test_transaction.pkl'))
    
    # 加载身份数据
    train_id = pd.read_pickle(os.path.join(data_dir, 'train_identity.pkl'))
    test_id = pd.read_pickle(os.path.join(data_dir, 'test_identity.pkl'))
    
    # 合并
    train = train_trans.merge(train_id, on='TransactionID', how='left')
    test = test_trans.merge(test_id, on='TransactionID', how='left')
    
    print(f"训练集: {len(train)}, 测试集: {len(test)}")
    print(f"欺诈率: train={train['isFraud'].mean():.4f}, test=N/A")
    
    return train, test


def process_ieee_to_sequences(
    df: pd.DataFrame,
    seq_len: int = 25,
    history_days: int = 28,
    feature_eng: AntiCorrosionFeatureEngineering = None,
) -> tuple:
    """
    将 DataFrame 转换为序列数据
    
    Args:
        df: 交易数据 DataFrame
        seq_len: 序列长度
        history_days: 历史天数
        feature_eng: 防腐特征工程实例
        
    Returns:
        tuple: (features, labels, time_deltas, metadata)
    """
    if feature_eng is None:
        feature_eng = AntiCorrosionFeatureEngineering(history_days=history_days)
    
    # 按客户分组
    if 'card1' in df.columns:
        customer_col = 'card1'
    elif 'TransactionID' in df.columns:
        customer_col = 'TransactionID'
    else:
        customer_col = df.columns[0]
    
    df = df.sort_values(['TransactionDT', 'TransactionID'])
    
    # 特征列
    feature_cols = [
        'TransactionAmt',  # 金额
        'card1',  # 卡号 (用于计算时间间隔)
        'ProductCD',
        'card4',
        'addr1',
    ]
    
    # 过滤存在的列
    feature_cols = [c for c in feature_cols if c in df.columns]
    
    all_features = []
    all_labels = []
    all_time_deltas = []
    all_metadata = []
    
    # 时间范围
    min_time = df['TransactionDT'].min()
    max_time = df['TransactionDT'].max()
    time_range_days = (max_time - min_time) / (86400 * 30)  # 转换为月
    
    # 按客户分组处理
    grouped = df.groupby(customer_col) if customer_col in df.columns else [(None, df)]
    
    for customer_id, group in grouped:
        if customer_id is None:
            continue
            
        group = group.sort_values('TransactionDT')
        
        # 计算时间间隔 (秒)
        if len(group) > 1:
            group['time_diff'] = group['TransactionDT'].diff().fillna(0)
        else:
            group['time_diff'] = [0]
        
        # 计算时间增量 (天)
        group['time_delta_days'] = (group['TransactionDT'] - min_time) / 86400
        
        # 提取特征
        raw_features = group[feature_cols].values
        labels = group['isFraud'].values if 'isFraud' in group.columns else np.zeros(len(group))
        
        # 转换为防腐特征
        try:
            anti_features = feature_eng.transform_sequence(raw_features)
        except Exception as e:
            print(f"Error processing customer {customer_id}: {e}")
            continue
        
        # 创建滑动窗口序列
        for i in range(len(anti_features)):
            start_idx = max(0, i - seq_len + 1)
            end_idx = i + 1
            
            seq = anti_features[start_idx:end_idx]
            
            # Padding
            if len(seq) < seq_len:
                padding = np.zeros((seq_len - len(seq), anti_features.shape[1]), dtype=np.float32)
                seq = np.vstack([padding, seq])
            
            # 标签: 使用序列末尾的标签
            label = labels[i] if i < len(labels) else 0
            
            # 时间衰减: 距离起始时间的天数
            time_delta = group['time_delta_days'].iloc[i] if i < len(group) else 0
            
            all_features.append(seq)
            all_labels.append(label)
            all_time_deltas.append(time_delta)
            all_metadata.append({
                'customer_id': customer_id,
                'transaction_idx': i,
                'time_delta_days': float(time_delta),
            })
    
    X = np.array(all_features, dtype=np.float32)
    y = np.array(all_labels, dtype=np.float32)
    time_deltas = np.array(all_time_deltas, dtype=np.float32)
    
    print(f"生成了 {len(X)} 个序列样本")
    print(f"欺诈率: {y.mean():.4f}")
    
    return X, y, time_deltas, all_metadata


def split_oot(
    X: np.ndarray,
    y: np.ndarray,
    time_deltas: np.ndarray,
    metadata: list,
    test_ratio: float = 0.2,
) -> tuple:
    """
    按时间顺序划分 OOT (Out-of-Time) 训练/测试集
    
    这模拟了真实部署场景: 用历史数据训练, 用未来数据测试
    """
    # 按时间增量排序
    sorted_indices = np.argsort(time_deltas)
    
    X_sorted = X[sorted_indices]
    y_sorted = y[sorted_indices]
    time_deltas_sorted = time_deltas[sorted_indices]
    metadata_sorted = [metadata[i] for i in sorted_indices]
    
    # 计算分割点
    n_samples = len(X_sorted)
    split_idx = int(n_samples * (1 - test_ratio))
    
    X_train = X_sorted[:split_idx]
    X_test = X_sorted[split_idx:]
    y_train = y_sorted[:split_idx]
    y_test = y_sorted[split_idx:]
    time_deltas_train = time_deltas_sorted[:split_idx]
    time_deltas_test = time_deltas_sorted[split_idx:]
    metadata_train = metadata_sorted[:split_idx]
    metadata_test = metadata_sorted[split_idx:]
    
    # 计算时间衰减 (相对于训练集结束时间)
    max_train_time = time_deltas_train.max()
    time_deltas_train_adjusted = max_train_time - time_deltas_train
    time_deltas_test_adjusted = max_train_time - time_deltas_test
    
    print(f"\nOOT 划分结果:")
    print(f"训练集: {len(X_train)} 样本")
    print(f"  时间范围: {time_deltas_train.min():.1f} - {time_deltas_train.max():.1f} 天")
    print(f"  欺诈率: {y_train.mean():.4f}")
    print(f"测试集: {len(X_test)} 样本")
    print(f"  时间范围: {time_deltas_test.min():.1f} - {time_deltas_test.max():.1f} 天")
    print(f"  欺诈率: {y_test.mean():.4f}")
    print(f"时间间隔: {max_train_time:.1f} 天")
    
    return (
        X_train, X_test,
        y_train, y_test,
        time_deltas_train_adjusted, time_deltas_test_adjusted,
        metadata_train, metadata_test,
    )


def save_preprocessed_data(
    output_dir: str,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    time_deltas_train: np.ndarray,
    time_deltas_test: np.ndarray,
    metadata: dict = None,
):
    """保存预处理数据"""
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存数据
    np.save(os.path.join(output_dir, f'X_train_{timestamp}.npy'), X_train)
    np.save(os.path.join(output_dir, f'X_test_{timestamp}.npy'), X_test)
    np.save(os.path.join(output_dir, f'y_train_{timestamp}.npy'), y_train)
    np.save(os.path.join(output_dir, f'y_test_{timestamp}.npy'), y_test)
    np.save(os.path.join(output_dir, f'time_delta_train_{timestamp}.npy'), time_deltas_train)
    np.save(os.path.join(output_dir, f'time_delta_test_{timestamp}.npy'), time_deltas_test)
    
    # 保存元数据
    meta = {
        'timestamp': timestamp,
        'n_features': int(X_train.shape[-1]),
        'seq_len': int(X_train.shape[1]),
        'n_train': len(X_train),
        'n_test': len(X_test),
        'fraud_rate_train': float(y_train.mean()),
        'fraud_rate_test': float(y_test.mean()),
        'time_delta_train_min': float(time_deltas_train.min()),
        'time_delta_train_max': float(time_deltas_train.max()),
        'time_delta_test_min': float(time_deltas_test.min()),
        'time_delta_test_max': float(time_deltas_test.max()),
    }
    if metadata:
        meta.update(metadata)
    
    with open(os.path.join(output_dir, f'metadata_{timestamp}.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"\n数据已保存到: {output_dir}")
    print(f"时间戳: {timestamp}")
    
    return timestamp


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='防腐特征预处理脚本')
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default=None,
        help='原始数据目录 (IEEE 数据)',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/Users/matt/Exp/outputs/ieee_antifraud_v2',
        help='输出目录',
    )
    parser.add_argument(
        '--seq_len',
        type=int,
        default=25,
        help='序列长度',
    )
    parser.add_argument(
        '--history_days',
        type=int,
        default=28,
        help='历史天数 (用于计算基线统计)',
    )
    parser.add_argument(
        '--test_ratio',
        type=float,
        default=0.2,
        help='测试集比例 (按时间顺序)',
    )
    parser.add_argument(
        '--decay_lambda',
        type=float,
        default=0.025,
        help='时间衰减系数',
    )
    
    args = parser.parse_args()
    
    # 创建特征工程
    feature_eng = AntiCorrosionFeatureEngineering(
        history_days=args.history_days
    )
    
    if args.data_dir:
        # 从原始数据处理
        print("从原始数据处理...")
        train, test = load_ieee_data(args.data_dir)
        
        # 处理训练集
        print("\n处理训练集...")
        X_train, y_train, time_deltas_train, metadata_train = process_ieee_to_sequences(
            train,
            seq_len=args.seq_len,
            history_days=args.history_days,
            feature_eng=feature_eng,
        )
        
        # 处理测试集
        print("\n处理测试集...")
        X_test, y_test, time_deltas_test, metadata_test = process_ieee_to_sequences(
            test,
            seq_len=args.seq_len,
            history_days=args.history_days,
            feature_eng=feature_eng,
        )
        
        # OOT 划分 (合并后按时间划分)
        print("\n执行 OOT 划分...")
        X_all = np.concatenate([X_train, X_test], axis=0)
        y_all = np.concatenate([y_train, y_test], axis=0)
        time_deltas_all = np.concatenate([time_deltas_train, time_deltas_test], axis=0)
        metadata_all = metadata_train + metadata_test
        
        (
            X_train, X_test,
            y_train, y_test,
            time_deltas_train, time_deltas_test,
            metadata_train, metadata_test,
        ) = split_oot(
            X_all, y_all, time_deltas_all, metadata_all,
            test_ratio=args.test_ratio,
        )
    else:
        print("未提供数据目录, 使用模拟数据...")
        
        # 模拟数据
        n_train = 10000
        n_test = 2000
        seq_len = args.seq_len
        n_features = 13  # 防腐特征维度
        
        X_train = np.random.randn(n_train, seq_len, n_features).astype(np.float32)
        X_test = np.random.randn(n_test, seq_len, n_features).astype(np.float32)
        
        # 模拟标签 (不平衡)
        y_train = (np.random.rand(n_train) < 0.05).astype(np.float32)
        y_test = (np.random.rand(n_test) < 0.05).astype(np.float32)
        
        # 模拟时间衰减
        time_deltas_train = np.random.rand(n_train) * 365  # 0-365 天
        time_deltas_test = np.random.rand(n_test) * 365 + 365  # 365-730 天
        
        # 调整时间衰减
        max_train_time = time_deltas_train.max()
        time_deltas_train = max_train_time - time_deltas_train
        time_deltas_test = max_train_time - time_deltas_test
        
        print(f"模拟数据: 训练集 {n_train}, 测试集 {n_test}")
    
    # 保存
    timestamp = save_preprocessed_data(
        args.output_dir,
        X_train, X_test,
        y_train, y_test,
        time_deltas_train, time_deltas_test,
        metadata={
            'seq_len': args.seq_len,
            'history_days': args.history_days,
            'decay_lambda': args.decay_lambda,
        },
    )
    
    print("\n✅ 预处理完成!")
    print(f"使用命令运行训练:")
    print(f"python train_timemoe_antifraud_v2.py --data_dir {args.output_dir} --timestamp {timestamp}")


if __name__ == '__main__':
    main()
