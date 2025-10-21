#!/usr/bin/env python3
"""
快速测试脚本：仅测试改进后的强化学习方法
"""

import numpy as np
import torch

from src.graph_simulator import create_test_graph, GraphFlipSimulator
from solutions.reinforcement_learning_inference import ReinforcementLearningInference

# 创建测试数据
edges, num_vertices = create_test_graph()
simulator = GraphFlipSimulator(edges, num_vertices)

# 生成真实概率（范围更广）
num_edges = len(edges)
true_probabilities = np.random.rand(num_edges)

print("=" * 60)
print("快速测试：改进的强化学习方法")
print("=" * 60)
print(f"真实边概率:")
print(f"  范围: [{true_probabilities.min():.3f}, {true_probabilities.max():.3f}]")
print(f"  方差: {np.var(true_probabilities):.4f}")
print(f"  详细: {true_probabilities}")
print()

# 生成观测数据
num_samples = 50000  # 减少样本数以加快测试
observations = simulator.simulate_flips(true_probabilities, num_samples)
print(f"生成 {num_samples} 个观测样本")
print()

# 测试强化学习方法（仅一个起点，减少迭代次数以加快测试）
print("-" * 60)
print("测试改进的强化学习方法（单起点，500次迭代）")
print("-" * 60)

rl_inferencer = ReinforcementLearningInference(edges, num_vertices)

# 临时修改为单起点快速测试
import types

def quick_infer(self, observations, num_episodes=500, learning_rate=0.1, verbose=True):
    """快速测试版本：仅使用一个起点"""
    obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
    edge_indices = torch.tensor(self.edges, device=self.device)
    
    # 智能初始化
    logits = self._smart_initialization(obs_tensor, edge_indices)
    logits.requires_grad = True
    
    optimizer = torch.optim.Adam([logits], lr=learning_rate)
    
    initial_temp = 10.0
    final_temp = 0.1
    
    for episode in range(num_episodes):
        temp = final_temp + (initial_temp - final_temp) * (1 - episode / num_episodes) ** 2
        
        optimizer.zero_grad()
        
        epsilon = 0.3 * (1 - episode / num_episodes)
        noise = torch.randn_like(logits) * epsilon * temp
        noisy_logits = logits + noise
        
        edge_probs = torch.sigmoid(noisy_logits / temp)
        
        nll_loss = self._calculate_loss_gpu(obs_tensor, edge_probs, edge_indices)
        
        variance_loss = -torch.var(edge_probs)
        variance_weight = 10.0
        
        l1_loss = torch.mean(torch.abs(edge_probs - 0.5))
        l1_weight = 5.0
        
        midpoint_penalty = torch.mean((edge_probs - 0.5) ** 2)
        midpoint_weight = 3.0
        
        nll_weight = 1.0 / (1.0 + episode / 100.0)
        total_loss = (nll_weight * nll_loss 
                    + variance_weight * variance_loss
                    - l1_weight * l1_loss
                    - midpoint_weight * midpoint_penalty)
        
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([logits], max_norm=1.0)
        optimizer.step()
        
        # 强制重启
        if episode % 200 == 0 and episode > 0:
            with torch.no_grad():
                current_var = torch.var(edge_probs)
                if current_var < 0.01:
                    num_perturb = self.num_edges // 2
                    perturb_indices = torch.randperm(self.num_edges)[:num_perturb]
                    logits[perturb_indices] += torch.randn(num_perturb, device=self.device) * 3.0
                    if verbose:
                        print(f"  [重启] Episode {episode}: 方差过低({current_var:.4f})，强制扰动{num_perturb}条边")
        
        if verbose and episode % 50 == 0:
            final_probs = torch.sigmoid(logits)
            print(f"Episode {episode:3d}, NLL: {nll_loss.item():.4f}, "
                  f"Total: {total_loss.item():.4f}, Var: {torch.var(final_probs).item():.4f}, "
                  f"Range: [{final_probs.min().item():.3f}, {final_probs.max().item():.3f}]")
    
    final_probs = torch.sigmoid(logits)
    return final_probs.detach().cpu().numpy()

# 替换方法
rl_inferencer.infer_edge_probabilities = types.MethodType(quick_infer, rl_inferencer)

# 运行推断
predicted_probs = rl_inferencer.infer_edge_probabilities(observations, num_episodes=500, verbose=True)

print()
print("=" * 60)
print("结果对比")
print("=" * 60)
print(f"预测边概率:")
print(f"  范围: [{predicted_probs.min():.3f}, {predicted_probs.max():.3f}]")
print(f"  方差: {np.var(predicted_probs):.4f}")
print(f"  详细: {predicted_probs}")
print()

# 计算误差
mae = np.mean(np.abs(predicted_probs - true_probabilities))
print(f"平均绝对误差 (MAE): {mae:.4f}")
print()

# 对比分析
print("逐边对比（前10条边）:")
print(f"{'边ID':<5} {'真实':<8} {'预测':<8} {'误差':<8}")
print("-" * 35)
for i in range(min(10, num_edges)):
    error = abs(predicted_probs[i] - true_probabilities[i])
    print(f"{i:<5} {true_probabilities[i]:<8.4f} {predicted_probs[i]:<8.4f} {error:<8.4f}")

print()
print("关键指标:")
print(f"  真实概率方差: {np.var(true_probabilities):.4f}")
print(f"  预测概率方差: {np.var(predicted_probs):.4f}")
print(f"  真实概率范围: [{true_probabilities.min():.3f}, {true_probabilities.max():.3f}]")
print(f"  预测概率范围: [{predicted_probs.min():.3f}, {predicted_probs.max():.3f}]")

