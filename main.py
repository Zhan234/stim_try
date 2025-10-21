#!/usr/bin/env python3
"""
主程序：测试所有推断方法
"""

import numpy as np
import matplotlib.pyplot as plt
import torch
from typing import Dict, Any

from src.graph_simulator import create_test_graph, GraphFlipSimulator
from src.visualization import visualize_results, plot_comparison
from solutions.correlation_inference import CorrelationBasedInference
from solutions.reinforcement_learning_inference import ReinforcementLearningInference
from solutions.soft_xor_inference import SoftXORGradientInference, StableSoftXORGradientInference

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

NUM_SAMPLES = 100000
NUM_EPISODES = 1000
NUM_ITERATIONS = 1000

def generate_test_data(num_samples: int = 1000):
    """
    统一生成测试数据，确保所有方法使用相同的观测数据
    """
    # 创建图结构
    edges, num_vertices = create_test_graph()
    
    # 创建模拟器
    simulator = GraphFlipSimulator(edges, num_vertices)
    
    # 设置真实的边概率：初始化时为每条边生成随机概率
    num_edges = len(edges)
    true_probabilities = np.random.rand(num_edges)
    
    # 生成观测数据（所有方法共用）
    observations = simulator.simulate_flips(true_probabilities, num_samples)
    
    return {
        'edges': edges,
        'num_vertices': num_vertices,
        'simulator': simulator,
        'true_probabilities': true_probabilities,
        'observations': observations
    }


def test_all_inference_methods(test_data: Dict[str, Any]) -> Dict[str, Any]:
    edges = test_data['edges']
    num_vertices = test_data['num_vertices']
    observations = test_data['observations']
    true_probabilities = test_data['true_probabilities']
    
    print(f"图结构：{num_vertices}个顶点，{len(edges)}条边")
    print(f"真实边概率: {true_probabilities}")
    print(f"观测样本数量: {observations.shape[0]}")
    print()
    
    results = {'true': true_probabilities}
    
    # 方法1：基于correlation库的推断
    print("\n" + "-" * 40)
    print("方法1：基于correlation库的推断")
    print("-" * 40)
    correlation_inferencer = CorrelationBasedInference(edges, num_vertices)
    correlation_probs = correlation_inferencer.infer_edge_probabilities(observations)
    correlation_advanced_probs = correlation_inferencer.advanced_correlation_inference(observations)
    
    print(f"基础相关性推断: {correlation_probs}")
    print(f"高级相关性推断: {correlation_advanced_probs}")
    
    results['correlation'] = correlation_probs
    results['correlation_advanced'] = correlation_advanced_probs
    
    # 方法2：基于强化学习的推断
    print("\n" + "-" * 40)
    print("方法2：基于强化学习的推断")
    print("-" * 40)
    rl_inferencer = ReinforcementLearningInference(edges, num_vertices)
    rl_probs = rl_inferencer.infer_edge_probabilities(observations, num_episodes=NUM_EPISODES, verbose=True)
    
    print(f"强化学习推断: {rl_probs}")
    results['rl'] = rl_probs
    
    # 方法3：基于soft-XOR的梯度下降推断
    print("\n" + "-" * 40)
    print("方法3：基于soft-XOR的梯度下降推断")
    print("-" * 40)
    soft_xor_inferencer = SoftXORGradientInference(edges, num_vertices)
    soft_xor_probs = soft_xor_inferencer.infer_edge_probabilities(observations, num_iterations=NUM_ITERATIONS, verbose=True)
    
    print(f"Soft-XOR推断: {soft_xor_probs}")
    results['soft_xor'] = soft_xor_probs
    
    # 方法4：稳定的soft-XOR方法
    print("\n" + "-" * 40)
    print("方法4：稳定的soft-XOR梯度下降推断")
    print("-" * 40)
    stable_soft_xor_inferencer = StableSoftXORGradientInference(edges, num_vertices)
    stable_soft_xor_probs = stable_soft_xor_inferencer.infer_edge_probabilities(
        observations, num_iterations=NUM_ITERATIONS, verbose=True)
    
    print(f"稳定Soft-XOR推断: {stable_soft_xor_probs}")
    results['stable_soft_xor'] = stable_soft_xor_probs
    
    # 计算误差
    print("\n" + "=" * 60)
    print("推断误差对比")
    print("=" * 60)
    
    errors = {}
    sampling_distances = {}
    
    for method_name, method_probs in results.items():
        if method_name != 'true':
            # 传统误差：平均绝对误差
            error = np.mean(np.abs(method_probs - true_probabilities))
            errors[method_name] = error
            
            # 新的衡量指标：基于采样的节点值平均距离差距
            sampling_distance = test_data['simulator'].calculate_sampling_distance_metric(
                true_probabilities, method_probs, n_samples=100
            )
            sampling_distances[method_name] = sampling_distance
            
            print(f"{method_name:25s}: 传统误差={error:.4f}, 采样距离={sampling_distance:.4f}")
    
    results['errors'] = errors
    results['sampling_distances'] = sampling_distances
    
    return results


def main():
    # 显示GPU信息
    print("=" * 60)
    print("系统信息")
    print("=" * 60)
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU设备: {torch.cuda.get_device_name(0)}")
        print(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("使用CPU计算")
    print()
    
    test_data = generate_test_data(num_samples=NUM_SAMPLES)
    
    results = test_all_inference_methods(test_data)
    
    plot_comparison(results)
    
    visualize_results(test_data, results)
    
    return results


if __name__ == "__main__":
    results = main()
