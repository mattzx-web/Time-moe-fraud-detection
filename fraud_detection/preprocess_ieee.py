#!/usr/bin/env python3
"""
IEEE Fraud Detection 数据预处理脚本
将原始数据转换为 TIME-MOE 训练格式

功能:
1. 合并交易和身份数据
2. 提取时序特征 (时间、金额、周期等)
3. 构建图谱特征 (实体频率、聚合统计)
4. 生成触发点标签 (is_trigger_point)
5. 创建滑动窗口序列
6. 保存为 PyTorch Dataset 格式
"""

import os
import json
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader


# ============================================================================
# 配置
# ============================================================================
FEATURE_CONFIG = {
    # 基础数值特征
    'basic_features': [
        'TransactionAmt', 'card1', 'card2', 'card3', 'card4',
        'addr1', 'addr2', 'dist1', 'dist2'
    ],

    # 时间特征 (从 TransactionDT 提取)
    'time_features': [
        'hour_sin', 'hour_cos', 'day_sin', 'day_cos', 'day_of_month_sin', 'day_of_month_cos',
        'is_night', 'is_weekend'
    ],

    # 金额特征
    'amount_features': [
        'amt_log', 'amt_zscore', 'amt_to_card_mean_ratio', 'amt_to_card_max_ratio'
    ],

    # C 特征 (Vesta 计数器特征)
    'c_features': [f'C{i}' for i in range(1, 15)],

    # D 特征 (时间增量特征)
    'd_features': [f'D{i}' for i in range(1, 16)],

    # M 特征 (匹配特征)
    'm_features': ['M1', 'M2', 'M3', 'M4', 'M5', 'M6', 'M7', 'M8', 'M9'],

    # V 特征 (Vesta 特征, 取前 50 个)
    'v_features': [f'V{i}' for i in range(1, 51)],

    # ID 特征 (来自 identity 表)
    'id_features': ['id_01', 'id_02', 'id_05', 'id_06', 'id_12', 'id_15', 'id_17', 'id_19', 'id_20', 'id_21', 'id_22', 'id_23', 'id_24', 'id_25', 'id_26', 'id_27', 'id_28', 'id_29', 'id_31', 'id_33', 'id_35'],
}

# 图谱特征配置
GRAPH_CONFIG = {
    'entity_cols': ['card1', 'card2', 'addr1', 'addr2', 'ProductCD'],
    'pair_cols': [('card1', 'card2'), ('card1', 'addr1'), ('addr1', 'addr2')],
    'entity_key_cols': ['TransactionAmt_bin', 'ProductCD'],  # 用于构建 Entity_Key
}

# 时序配置
SEQUENCE_CONFIG = {
    'seq_len': 25,
    'n_baseline': 5,
    'n_trigger': 20,
    'trigger_threshold': 0.95,  # 触发点阈值 (95 分位数)
}


# ============================================================================
# 特征工程
# ============================================================================
def extract_time_features(df):
    """提取时间特征"""
    # TransactionDT 是 Unix 时间戳 (秒)
    df['hour'] = (df['TransactionDT'] / 3600) % 24
    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)

    df['day'] = (df['TransactionDT'] / 86400) % 7
    df['day_sin'] = np.sin(2 * np.pi * df['day'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day'] / 7)

    df['day_of_month'] = (df['TransactionDT'] / 86400) % 30
    df['day_of_month_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 30)
    df['day_of_month_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 30)

    # 夜间交易 (0-6 点)
    df['is_night'] = ((df['hour'] >= 0) & (df['hour'] < 6)).astype(int)

    # 周末交易
    df['is_weekend'] = (df['day'] >= 5).astype(int)

    return df


def extract_amount_features(df, card_stats=None):
    """提取金额特征"""
    df['amt_log'] = np.log1p(df['TransactionAmt'])

    # 金额 Z-score (基于全局统计)
    mean_amt = df['TransactionAmt'].mean()
    std_amt = df['TransactionAmt'].std() + 1e-10
    df['amt_zscore'] = (df['TransactionAmt'] - mean_amt) / std_amt

    return df


def compute_card_statistics(df, card_col='card1'):
    """计算卡级别统计 (用于特征工程)"""
    card_stats = df.groupby(card_col)['TransactionAmt'].agg(['mean', 'std', 'max', 'count']).reset_index()
    card_stats.columns = [card_col, f'{card_col}_amt_mean', f'{card_col}_amt_std', f'{card_col}_amt_max', f'{card_col}_tx_count']

    return card_stats


def add_card_features(df, card_stats):
    """添加卡级别特征"""
    df = df.merge(card_stats, on='card1', how='left')

    # 金额相对于卡均值的比值
    df[f'amt_to_card_mean_ratio'] = df['TransactionAmt'] / (df['card1_amt_mean'] + 1)
    df[f'amt_to_card_max_ratio'] = df['TransactionAmt'] / (df['card1_amt_max'] + 1)

    return df


def compute_entity_frequencies(df, entity_cols):
    """计算实体频率特征"""
    freq_features = {}

    for col in entity_cols:
        if col in df.columns:
            freq_map = df[col].value_counts().to_dict()
            freq_features[f'{col}_freq'] = df[col].map(freq_map).fillna(0).values
            freq_features[f'{col}_freq_log'] = np.log1p(freq_features[f'{col}_freq'])

    return freq_features


def compute_graph_features(df, entity_cols=['card1', 'card2', 'addr1']):
    """计算图谱相关特征"""
    graph_features = {}

    # 实体唯一账户数 (用于检测群控扫卡)
    for col in entity_cols:
        if col not in df.columns:
            continue

        # 窗口内去重账户数 (模拟实时计算)
        # 简化: 使用全局统计
        entity_counts = df.groupby(col)['TransactionID'].nunique().to_dict()
        graph_features[f'{col}_unique_tx_count'] = df[col].map(entity_counts).fillna(0).values
        graph_features[f'{col}_unique_tx_log'] = np.log1p(graph_features[f'{col}_unique_tx_count'])

    # 构建 Entity_Key = cashnote + "_" + pos_entry_md_cd
    if 'ProductCD' in df.columns:
        df['entity_key'] = df['ProductCD'].astype(str)
        if 'card4' in df.columns:
            df['entity_key'] = df['entity_key'] + '_' + df['card4'].fillna('unknown').astype(str)

        entity_key_counts = df.groupby('entity_key')['TransactionID'].nunique().to_dict()
        graph_features['entity_key_unique_cino'] = df['entity_key'].map(entity_key_counts).fillna(0).values
        graph_features['entity_key_unique_cino_log'] = np.log1p(graph_features['entity_key_unique_cino'])

    return graph_features


def identify_trigger_points(df, threshold=0.95):
    """识别行为突发锚点"""
    # 基于金额突变
    df['amt_change'] = df.groupby('card1')['TransactionAmt'].diff().fillna(0)
    df['amt_change_zscore'] = (df['amt_change'] - df['amt_change'].mean()) / (df['amt_change'].std() + 1e-10)

    # 基于交易频率突变 (需要时序数据, 这里用全局统计模拟)
    card_tx_counts = df.groupby('card1')['TransactionDT'].transform('count')
    df['card_tx_density'] = card_tx_counts / (df['TransactionDT'].max() - df['TransactionDT'].min() + 1)

    # 综合触发点
    amt_trigger = df['amt_change_zscore'] > threshold
    freq_trigger = df['card_tx_density'] > df['card_tx_density'].quantile(threshold)

    df['is_trigger_point'] = (amt_trigger | freq_trigger).astype(int)

    return df


# ============================================================================
# 数据加载与预处理
# ============================================================================
def load_and_preprocess_data(transaction_path, identity_path=None, n_samples=None, seed=42):
    """加载并预处理 IEEE 数据"""
    print(f"加载交易数据: {transaction_path}")
    df = pd.read_csv(transaction_path)

    # 加载身份数据并合并
    if identity_path and os.path.exists(identity_path):
        print(f"加载身份数据: {identity_path}")
        df_id = pd.read_csv(identity_path)
        df = df.merge(df_id, on='TransactionID', how='left')
        del df_id

    # 采样 (保持 fraud 比例)
    if n_samples:
        fraud_df = df[df['isFraud'] == 1]
        normal_df = df[df['isFraud'] == 0]

        n_fraud = min(int(n_samples * 0.035), len(fraud_df))  # 约 3.5% 欺诈率
        n_normal = n_samples - n_fraud

        sampled_fraud = fraud_df.sample(n=n_fraud, random_state=seed)
        sampled_normal = normal_df.sample(n=min(n_normal, len(normal_df)), random_state=seed)

        df = pd.concat([sampled_fraud, sampled_normal]).sample(frac=1, random_state=seed).reset_index(drop=True)
        print(f"采样完成: {len(df)} 条, 欺诈率: {df['isFraud'].mean():.4f}")

    # 提取时间特征
    print("提取时间特征...")
    df = extract_time_features(df)

    # 提取金额特征
    print("提取金额特征...")
    df = extract_amount_features(df)

    # 计算卡统计并添加特征
    print("计算卡级别统计...")
    card_stats = compute_card_statistics(df, 'card1')
    df = add_card_features(df, card_stats)

    # 计算实体频率
    print("计算实体频率...")
    entity_freq = compute_entity_frequencies(df, FEATURE_CONFIG['basic_features'])
    for key, val in entity_freq.items():
        df[key] = val

    # 计算图谱特征
    print("计算图谱特征...")
    graph_feat = compute_graph_features(df, entity_cols=['card1', 'card2', 'addr1'])
    for key, val in graph_feat.items():
        df[key] = val

    # 识别触发点
    print("识别触发点...")
    df = identify_trigger_points(df, threshold=SEQUENCE_CONFIG['trigger_threshold'])

    return df


def create_feature_matrix(df, feature_cols):
    """创建特征矩阵"""
    # 确保所有特征列存在
    available_cols = [col for col in feature_cols if col in df.columns]

    # 只保留数值列
    numeric_cols = []
    for col in available_cols:
        if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
            numeric_cols.append(col)
        else:
            # 尝试转换字符串列为数值
            try:
                df[col] = pd.to_numeric(df[col], errors='coerce')
                numeric_cols.append(col)
            except:
                print(f"跳过非数值列: {col}, dtype={df[col].dtype}")

    print(f"使用 {len(numeric_cols)} 个数值特征")

    # 填充缺失值
    X = df[numeric_cols].fillna(0).values.astype(np.float32)

    # 标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    return X, numeric_cols, scaler


def create_sequences(features, labels, seq_len=25, trigger_indices=None):
    """创建滑动窗口序列"""
    n = len(features)
    sequences = []
    sequence_labels = []
    sequence_indices = []

    for i in range(seq_len, n):
        seq = features[i - seq_len:i]
        lbl = labels[i - 1]  # 最后一个时间步的标签

        sequences.append(seq)
        sequence_labels.append(lbl)
        sequence_indices.append(i - 1)

    return np.array(sequences), np.array(sequence_labels), np.array(sequence_indices)


# ============================================================================
# PyTorch Dataset
# ============================================================================
class FraudSequenceDataset(Dataset):
    """欺诈检测时序数据集"""
    def __init__(self, features, labels, seq_len=25, is_train=True):
        self.features = features
        self.labels = labels
        self.seq_len = seq_len
        self.is_train = is_train

    def __len__(self):
        return max(0, len(self.features) - self.seq_len)

    def __getitem__(self, idx):
        start = idx
        end = idx + self.seq_len

        X = torch.tensor(self.features[start:end], dtype=torch.float32)
        y = torch.tensor(self.labels[end - 1], dtype=torch.float32)

        return X, y


class FraudTriggerDataset(Dataset):
    """基于触发点的数据集 - 以触发点为终点, 前向取序列"""
    def __init__(self, features, labels, trigger_indices, seq_len=25, n_baseline=5, n_trigger=20):
        self.features = features
        self.labels = labels
        self.trigger_indices = trigger_indices
        self.seq_len = seq_len
        self.n_baseline = n_baseline
        self.n_trigger = n_trigger

        # 计算有效触发点
        self.valid_triggers = [i for i in trigger_indices if i >= seq_len and i < len(features)]

    def __len__(self):
        return len(self.valid_triggers)

    def __getitem__(self, idx):
        trigger_pos = self.valid_triggers[idx]

        # 触发点前 n_baseline 笔历史 + 触发点后 n_trigger 笔 = seq_len
        start = trigger_pos - self.n_baseline
        end = trigger_pos + self.n_trigger

        X = torch.tensor(self.features[start:end], dtype=torch.float32)
        y = torch.tensor(self.labels[trigger_pos], dtype=torch.float32)

        return X, y


# ============================================================================
# 主函数
# ============================================================================
def preprocess_and_save(output_dir, transaction_path, identity_path=None,
                         n_samples=None, seq_len=25, seed=42):
    """预处理数据并保存"""
    print("=" * 60)
    print("IEEE Fraud Detection 数据预处理")
    print("=" * 60)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 1. 加载和预处理数据
    df = load_and_preprocess_data(transaction_path, identity_path, n_samples, seed)

    # 2. 定义特征列
    feature_cols = (
        FEATURE_CONFIG['basic_features'] +
        FEATURE_CONFIG['time_features'] +
        FEATURE_CONFIG['amount_features'] +
        FEATURE_CONFIG['c_features'] +
        FEATURE_CONFIG['d_features'] +
        FEATURE_CONFIG['v_features'] +
        FEATURE_CONFIG['id_features']
    )

    # 添加图谱特征列
    graph_cols = []
    for col in ['card1', 'card2', 'addr1']:
        graph_cols.extend([f'{col}_freq', f'{col}_freq_log', f'{col}_unique_tx_count', f'{col}_unique_tx_log'])
    graph_cols.extend(['entity_key_unique_cino', 'entity_key_unique_cino_log'])
    graph_cols.extend([f'card1_amt_mean', f'card1_amt_std', f'card1_amt_max', f'card1_tx_count',
                        'amt_to_card_mean_ratio', 'amt_to_card_max_ratio'])

    feature_cols.extend(graph_cols)
    feature_cols = list(set(feature_cols))

    # 3. 创建特征矩阵
    print("创建特征矩阵...")
    X, used_cols, scaler = create_feature_matrix(df, feature_cols)
    y = df['isFraud'].values

    print(f"特征矩阵: {X.shape}, 标签分布: 0={np.sum(y==0)}, 1={np.sum(y==1)}")

    # 4. 获取触发点索引
    trigger_indices = np.where(df['is_trigger_point'].values == 1)[0]
    print(f"触发点数量: {len(trigger_indices)}")

    # 5. 划分训练/测试 (按卡划分)
    print("划分数据集...")
    card_ids = df['card1'].values
    unique_cards = np.unique(card_ids)
    train_cards, test_cards = train_test_split(unique_cards, test_size=0.3, random_state=seed)

    train_mask = np.isin(card_ids, train_cards)
    test_mask = np.isin(card_ids, test_cards)

    X_train, X_test = X[train_mask], X[test_mask]
    y_train, y_test = y[train_mask], y[test_mask]

    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")

    # 6. 创建序列数据集
    print("创建序列数据集...")
    train_trigger_indices = trigger_indices[trigger_indices < len(X_train)]
    train_trigger_indices = train_trigger_indices[train_trigger_indices >= seq_len]

    # 过滤只保留训练集内的触发点
    train_trigger_mask = np.zeros(len(X_train), dtype=bool)
    for idx in train_trigger_indices:
        if idx < len(X_train):
            train_trigger_mask[idx] = True

    # 创建普通序列数据集
    train_dataset = FraudSequenceDataset(X_train, y_train, seq_len=seq_len, is_train=True)
    test_dataset = FraudSequenceDataset(X_test, y_test, seq_len=seq_len, is_train=False)

    # 创建触发点数据集
    train_trigger_dataset = FraudTriggerDataset(
        X_train, y_train,
        np.where(train_trigger_mask)[0],
        seq_len=seq_len,
        n_baseline=SEQUENCE_CONFIG['n_baseline'],
        n_trigger=SEQUENCE_CONFIG['n_trigger']
    )

    print(f"训练序列数据集: {len(train_dataset)} 样本")
    print(f"训练触发点数据集: {len(train_trigger_dataset)} 样本")
    print(f"测试序列数据集: {len(test_dataset)} 样本")

    # 7. 保存数据
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存 numpy 数组
    np.save(os.path.join(output_dir, f'X_train_{timestamp}.npy'), X_train)
    np.save(os.path.join(output_dir, f'X_test_{timestamp}.npy'), X_test)
    np.save(os.path.join(output_dir, f'y_train_{timestamp}.npy'), y_train)
    np.save(os.path.join(output_dir, f'y_test_{timestamp}.npy'), y_test)

    # 保存元数据
    metadata = {
        'timestamp': timestamp,
        'feature_cols': used_cols,
        'n_features': len(used_cols),
        'seq_len': seq_len,
        'train_size': len(X_train),
        'test_size': len(X_test),
        'fraud_rate_train': float(y_train.mean()),
        'fraud_rate_test': float(y_test.mean()),
        'trigger_count': int(len(trigger_indices)),
        'n_baseline': SEQUENCE_CONFIG['n_baseline'],
        'n_trigger': SEQUENCE_CONFIG['n_trigger'],
    }

    with open(os.path.join(output_dir, f'metadata_{timestamp}.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    # 保存 scaler 参数
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist()
    }
    with open(os.path.join(output_dir, f'scaler_params_{timestamp}.json'), 'w') as f:
        json.dump(scaler_params, f, indent=2)

    print(f"\n✅ 数据预处理完成!")
    print(f"输出目录: {output_dir}")
    print(f"时间戳: {timestamp}")

    return {
        'timestamp': timestamp,
        'metadata': metadata,
        'output_dir': output_dir
    }


# ============================================================================
# 命令行入口
# ============================================================================
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='IEEE Fraud Detection 数据预处理')

    parser.add_argument('--transaction_path', type=str,
                        default='/Users/matt/ieee-fraud-detection/train_transaction.csv',
                        help='交易数据路径')
    parser.add_argument('--identity_path', type=str,
                        default='/Users/matt/ieee-fraud-detection/train_identity.csv',
                        help='身份数据路径')
    parser.add_argument('--output_dir', type=str,
                        default='/Users/matt/Exp/outputs/ieee_preprocessed',
                        help='输出目录')
    parser.add_argument('--n_samples', type=int, default=None,
                        help='采样数量 (None 表示使用全部数据)')
    parser.add_argument('--seq_len', type=int, default=25,
                        help='序列长度')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')

    args = parser.parse_args()

    result = preprocess_and_save(
        output_dir=args.output_dir,
        transaction_path=args.transaction_path,
        identity_path=args.identity_path,
        n_samples=args.n_samples,
        seq_len=args.seq_len,
        seed=args.seed
    )

    print(f"\n可用数据文件:")
    print(f"  训练特征: {args.output_dir}/X_train_{result['timestamp']}.npy")
    print(f"  测试特征: {args.output_dir}/X_test_{result['timestamp']}.npy")
    print(f"  训练标签: {args.output_dir}/y_train_{result['timestamp']}.npy")
    print(f"  测试标签: {args.output_dir}/y_test_{result['timestamp']}.npy")
    print(f"  元数据: {args.output_dir}/metadata_{result['timestamp']}.json")