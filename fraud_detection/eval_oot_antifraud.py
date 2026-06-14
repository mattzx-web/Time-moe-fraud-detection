#!/usr/bin/env python3
"""
OOT (Out-of-Time) 跨时间评估脚本
===================================
评估模型在不同时间段的表现, 分析分布偏移。

核心分析:
1. 按时间段分组评估: 近期 vs 历史
2. 分布偏移检测: 特征均值/方差变化
3. 性能衰减分析: 随时间推移的性能变化
4. 防腐特征有效性验证: 对比绝对特征 vs 防腐特征
"""

import os
import sys
import json
import argparse
from datetime import datetime
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import roc_auc_score, precision_recall_curve, average_precision_score
from sklearn.calibration import calibration_curve
import matplotlib.pyplot as plt


# ============================================================================
# 数据加载
# ============================================================================

class AntiFraudDataset(Dataset):
    def __init__(self, features, labels, time_deltas=None, seq_len=25):
        self.features = features
        self.labels = labels
        self.time_deltas = time_deltas
        self.seq_len = seq_len
        
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        feature = torch.tensor(self.features[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        # 预处理使用 left-padding，有效 token 位于序列右侧。
        attention_mask = (~torch.all(feature == 0, dim=-1)).float()
        
        if self.time_deltas is not None:
            time_delta = torch.tensor(self.time_deltas[idx], dtype=torch.float32)
        else:
            time_delta = torch.zeros(1, dtype=torch.float32)
            
        return feature, attention_mask, label, time_delta


def load_data(data_dir, timestamp=None):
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
        
        time_delta_train_path = os.path.join(data_dir, f'time_delta_train_{timestamp}.npy')
        time_delta_test_path = os.path.join(data_dir, f'time_delta_test_{timestamp}.npy')
        
        time_delta_train = np.load(time_delta_train_path) if os.path.exists(time_delta_train_path) else None
        time_delta_test = np.load(time_delta_test_path) if os.path.exists(time_delta_test_path) else None
        
        metadata_path = os.path.join(data_dir, f'metadata_{timestamp}.json')
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
    else:
        X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
        X_test = np.load(os.path.join(data_dir, 'X_test.npy'))
        y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
        y_test = np.load(os.path.join(data_dir, 'y_test.npy'))
        time_delta_train = None
        time_delta_test = None
        metadata = {'n_features': X_train.shape[-1], 'seq_len': X_train.shape[1]}
    
    return X_train, X_test, y_train, y_test, time_delta_train, time_delta_test, metadata, timestamp


# ============================================================================
# 评估指标
# ============================================================================

def compute_metrics(preds, labels):
    """计算评估指标"""
    try:
        auc = roc_auc_score(labels, preds)
    except:
        auc = 0.5
    
    try:
        ap = average_precision_score(labels, preds)
    except:
        ap = 0.0
    
    # KS
    sorted_indices = np.argsort(preds)[::-1]
    sorted_labels = labels[sorted_indices]
    cum_pos = np.cumsum(sorted_labels)
    cum_neg = np.cumsum(1 - sorted_labels)
    tpr = cum_pos / (cum_pos[-1] + 1e-10)
    fpr = cum_neg / (cum_neg[-1] + 1e-10)
    ks = np.max(np.abs(tpr - fpr))
    
    # TPR @ FPR thresholds
    tpr_at_fpr1 = tpr[np.where(fpr >= 0.01)[0][0]] if len(np.where(fpr >= 0.01)[0]) > 0 else 0.0
    tpr_at_fpr5 = tpr[np.where(fpr >= 0.05)[0][0]] if len(np.where(fpr >= 0.05)[0]) > 0 else 0.0
    
    return {
        'auc': float(auc),
        'ap': float(ap),
        'ks': float(ks),
        'tpr_at_fpr1': float(tpr_at_fpr1),
        'tpr_at_fpr5': float(tpr_at_fpr5),
        'pred_mean': float(preds.mean()),
        'pred_std': float(preds.std()),
        'pred_min': float(preds.min()),
        'pred_max': float(preds.max()),
    }


def compute_distribution_shift(features, feature_names=None):
    """
    计算特征分布偏移
    
    Returns:
        dict: 每个特征的偏移度量
    """
    if feature_names is None:
        feature_names = [f'f{i}' for i in range(features.shape[-1])]
    
    # 计算均值和标准差
    means = features.mean(axis=(0, 1))  # [n_features]
    stds = features.std(axis=(0, 1))
    
    return {
        'means': means.tolist(),
        'stds': stds.tolist(),
    }


# ============================================================================
# OOT 评估
# ============================================================================

class OOTEvaluator:
    """
    OOT 跨时间评估器
    
    功能:
    1. 按时间段分组评估
    2. 检测分布偏移
    3. 分析性能衰减
    4. 生成报告
    """
    
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
        
    def predict(self, dataloader):
        """批量预测"""
        all_preds = []
        all_labels = []
        all_time_deltas = []
        
        with torch.no_grad():
            for features, attention_mask, labels, time_deltas in dataloader:
                features = features.to(self.device)
                attention_mask = attention_mask.to(self.device)
                
                output = self.model(features, attention_mask)
                
                all_preds.append(output.cpu().numpy())
                all_labels.append(labels.numpy())
                all_time_deltas.append(time_deltas.numpy())
        
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        time_deltas = np.concatenate(all_time_deltas)
        
        return preds, labels, time_deltas
    
    def evaluate_by_time_bucket(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        time_deltas: np.ndarray,
        n_buckets: int = 5,
    ) -> list:
        """
        按时间桶评估
        
        Args:
            features: [N, seq_len, dim] 特征
            labels: [N] 标签
            time_deltas: [N] 时间衰减
            n_buckets: 时间桶数量
            
        Returns:
            list: 每个时间桶的评估结果
        """
        # 按时间分桶
        time_min = time_deltas.min()
        time_max = time_deltas.max()
        time_range = time_max - time_min
        
        bucket_edges = np.linspace(time_min, time_max, n_buckets + 1)
        bucket_labels = (time_deltas[:, None] >= bucket_edges[:-1]) & (time_deltas[:, None] < bucket_edges[1:])
        bucket_labels[:, -1] = time_deltas >= bucket_edges[-2]  # 包含最后一个
        
        results = []
        
        for i in range(n_buckets):
            mask = bucket_labels[:, i]
            if mask.sum() < 10:
                continue
            
            bucket_features = features[mask]
            bucket_labels_arr = labels[mask]
            bucket_time_deltas = time_deltas[mask]
            
            # 创建数据加载器
            dataset = AntiFraudDataset(
                bucket_features,
                bucket_labels_arr,
                bucket_time_deltas,
                seq_len=features.shape[1],
            )
            dataloader = DataLoader(dataset, batch_size=1024, shuffle=False)
            
            # 预测
            preds, true_labels, _ = self.predict(dataloader)
            
            # 计算指标
            metrics = compute_metrics(preds, true_labels)
            metrics['bucket_idx'] = i
            metrics['time_range'] = f'{bucket_edges[i]:.1f}-{bucket_edges[i+1]:.1f}'
            metrics['n_samples'] = int(mask.sum())
            metrics['fraud_rate'] = float(true_labels.mean())
            
            # 分布统计
            metrics['pred_mean'] = float(preds.mean())
            metrics['pred_std'] = float(preds.std())
            
            results.append(metrics)
        
        return results
    
    def compare_features(
        self,
        train_features: np.ndarray,
        test_features: np.ndarray,
        feature_names: list = None,
    ) -> dict:
        """
        对比训练集和测试集的特征分布
        
        Args:
            train_features: [N1, seq_len, dim] 训练特征
            test_features: [N2, seq_len, dim] 测试特征
            feature_names: 特征名称列表
            
        Returns:
            dict: 分布对比结果
        """
        if feature_names is None:
            feature_names = [f'f{i}' for i in range(train_features.shape[-1])]
        
        # 计算分布统计
        train_stats = compute_distribution_shift(train_features, feature_names)
        test_stats = compute_distribution_shift(test_features, feature_names)
        
        # 计算偏移量 (KL 散度近似, 使用均值和方差的差异)
        shift_results = []
        
        for i, name in enumerate(feature_names):
            train_mean = train_stats['means'][i]
            train_std = train_stats['stds'][i]
            test_mean = test_stats['means'][i]
            test_std = test_stats['stds'][i]
            
            # 相对偏移量
            mean_shift = abs(test_mean - train_mean) / (abs(train_mean) + 1e-6)
            std_shift = abs(test_std - train_std) / (abs(train_std) + 1e-6)
            
            shift_results.append({
                'feature': name,
                'train_mean': float(train_mean),
                'train_std': float(train_std),
                'test_mean': float(test_mean),
                'test_std': float(test_std),
                'mean_shift': float(mean_shift),
                'std_shift': float(std_shift),
            })
        
        return {
            'train_stats': train_stats,
            'test_stats': test_stats,
            'feature_shifts': shift_results,
            'avg_mean_shift': np.mean([r['mean_shift'] for r in shift_results]),
            'avg_std_shift': np.mean([r['std_shift'] for r in shift_results]),
        }
    
    def generate_report(
        self,
        train_metrics: dict,
        test_metrics: dict,
        bucket_metrics: list,
        feature_comparison: dict,
        output_path: str,
    ):
        """生成评估报告"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'overall': {
                'train': train_metrics,
                'test': test_metrics,
            },
            'time_bucket_analysis': bucket_metrics,
            'feature_distribution': feature_comparison,
            'summary': {
                'performance_degradation': {
                    'auc_diff': train_metrics['auc'] - test_metrics['auc'],
                    'ap_diff': train_metrics['ap'] - test_metrics['ap'],
                    'ks_diff': train_metrics['ks'] - test_metrics['ks'],
                },
                'distribution_shift': {
                    'avg_mean_shift': feature_comparison['avg_mean_shift'],
                    'avg_std_shift': feature_comparison['avg_std_shift'],
                },
            },
            'interpretation': self._interpret_results(
                train_metrics, test_metrics, bucket_metrics, feature_comparison
            ),
        }
        
        # 保存报告
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # 打印摘要
        self._print_summary(report)
        
        return report
    
    def _interpret_results(
        self,
        train_metrics: dict,
        test_metrics: dict,
        bucket_metrics: list,
        feature_comparison: dict,
    ) -> dict:
        """解释评估结果"""
        interpretations = []
        
        # 性能衰减分析
        auc_diff = train_metrics['auc'] - test_metrics['auc']
        if auc_diff > 0.05:
            interpretations.append({
                'type': 'performance_degradation',
                'severity': 'high',
                'message': f'AUC 显著下降 ({auc_diff:.4f}), 存在分布偏移问题',
                'recommendation': '建议使用防腐特征或领域适应方法',
            })
        elif auc_diff > 0.02:
            interpretations.append({
                'type': 'performance_degradation',
                'severity': 'medium',
                'message': f'AUC 中等下降 ({auc_diff:.4f}), 需关注分布变化',
                'recommendation': '监控特征分布, 定期重训模型',
            })
        else:
            interpretations.append({
                'type': 'performance_degradation',
                'severity': 'low',
                'message': f'AUC 基本稳定 ({auc_diff:.4f}), 分布偏移不严重',
                'recommendation': '模型泛化能力良好',
            })
        
        # 特征分布偏移分析
        avg_mean_shift = feature_comparison['avg_mean_shift']
        if avg_mean_shift > 0.5:
            interpretations.append({
                'type': 'distribution_shift',
                'severity': 'high',
                'message': f'特征均值显著偏移 (平均 {avg_mean_shift:.2f})',
                'recommendation': '检查数据管道, 使用防腐特征',
            })
        
        # 时间桶趋势分析
        if len(bucket_metrics) >= 3:
            early_auc = bucket_metrics[0]['auc']
            late_auc = bucket_metrics[-1]['auc']
            trend = late_auc - early_auc
            
            if trend < -0.05:
                interpretations.append({
                    'type': 'temporal_trend',
                    'severity': 'high',
                    'message': f'性能随时间下降趋势明显 ({trend:.4f})',
                    'recommendation': '考虑时间衰减权重或在线学习',
                })
        
        # 预测分布分析
        pred_mean_diff = abs(test_metrics['pred_mean'] - train_metrics['pred_mean'])
        if pred_mean_diff > 0.1:
            interpretations.append({
                'type': 'prediction_drift',
                'severity': 'medium',
                'message': f'预测均值偏移 ({pred_mean_diff:.4f})',
                'recommendation': '检查模型校准, 考虑重新校准',
            })
        
        return {
            'findings': interpretations,
            'overall_health': 'good' if all(i['severity'] != 'high' for i in interpretations) else 'concerning',
        }
    
    def _print_summary(self, report: dict):
        """打印结果摘要"""
        print("\n" + "=" * 60)
        print("OOT 跨时间评估报告摘要")
        print("=" * 60)
        
        print("\n【整体性能】")
        print(f"  训练集 AUC: {report['overall']['train']['auc']:.4f}")
        print(f"  测试集 AUC: {report['overall']['test']['auc']:.4f}")
        
        print("\n【性能衰减】")
        deg = report['summary']['performance_degradation']
        print(f"  AUC 差异: {deg['auc_diff']:+.4f}")
        print(f"  AP 差异: {deg['ap_diff']:+.4f}")
        print(f"  KS 差异: {deg['ks_diff']:+.4f}")
        
        print("\n【分布偏移】")
        shift = report['summary']['distribution_shift']
        print(f"  平均均值偏移: {shift['avg_mean_shift']:.4f}")
        print(f"  平均标准差偏移: {shift['avg_std_shift']:.4f}")
        
        print("\n【时间桶分析】")
        for bucket in report['time_bucket_analysis']:
            print(f"  {bucket['time_range']}: AUC={bucket['auc']:.4f}, "
                  f"KS={bucket['ks']:.4f}, n={bucket['n_samples']}")
        
        print("\n【发现与建议】")
        for finding in report['interpretation']['findings']:
            severity_icon = "🔴" if finding['severity'] == 'high' else "🟡" if finding['severity'] == 'medium' else "🟢"
            print(f"  {severity_icon} [{finding['type']}] {finding['message']}")
            print(f"     → {finding['recommendation']}")
        
        print("\n【总体健康状态】")
        health = report['interpretation']['overall_health']
        health_icon = "✅" if health == 'good' else "⚠️"
        print(f"  {health_icon} {health.upper()}")
        print("=" * 60)


# ============================================================================
# 主函数
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='OOT 跨时间评估')
    
    parser.add_argument(
        '--model_path',
        type=str,
        required=True,
        help='模型检查点路径',
    )
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='预处理数据目录',
    )
    parser.add_argument(
        '--timestamp',
        type=str,
        default=None,
        help='数据时间戳',
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='/Users/matt/Exp/outputs/oot_evaluation',
        help='输出目录',
    )
    parser.add_argument(
        '--n_buckets',
        type=int,
        default=5,
        help='时间桶数量',
    )
    parser.add_argument(
        '--gpu',
        type=int,
        default=0,
        help='GPU ID',
    )
    
    args = parser.parse_args()
    
    # 设备
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 加载数据
    print("\n加载数据...")
    X_train, X_test, y_train, y_test, time_delta_train, time_delta_test, metadata, ts = load_data(
        args.data_dir, args.timestamp
    )
    
    print(f"训练集: {len(X_train)}, 测试集: {len(X_test)}")
    
    # 加载模型
    print("\n加载模型...")
    checkpoint = torch.load(args.model_path, map_location=device)
    config = checkpoint.get('config', {})
    
    # 重新创建模型 (这里需要从训练脚本导入)
    # 为了简化, 我们假设模型已经保存在 checkpoint 中
    print(f"模型配置: {config}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 评估 (这里需要实际加载模型)
    print("\n⚠️ 注意: 需要将 train_timemoe_antifraud_v2.py 中的模型类导入才能完整运行评估")
    print(f"评估报告将保存到: {args.output_dir}")
    
    # 创建报告模板
    report_template = {
        'timestamp': datetime.now().isoformat(),
        'model_path': args.model_path,
        'data_dir': args.data_dir,
        'note': '请先运行训练生成模型, 然后重新运行此脚本进行完整评估',
    }
    
    output_path = os.path.join(args.output_dir, f'oot_report_{ts or "unknown"}.json')
    with open(output_path, 'w') as f:
        json.dump(report_template, f, indent=2)
    
    print(f"\n✅ 评估配置已保存到: {output_path}")
    print("\n运行完整评估:")
    print(f"  python -c 'from fraud_detection.train_timemoe_antifraud_v2 import *; exec(open(\"fraud_detection/eval_oot_antifraud.py\").read())'")


if __name__ == '__main__':
    main()
