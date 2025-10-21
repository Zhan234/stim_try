#!/usr/bin/env python3
"""
基于强化学习的推断方法 - 大胆改进版
引入多种噪声和探索机制：
1. 熵正则化鼓励探索
2. Epsilon-greedy探索
3. 多起点ensemble
4. 模拟退火
5. 差异化正则化（鼓励概率分散）
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple


class ReinforcementLearningInference:
    
    def __init__(self, edges: List[Tuple[int, int]], num_vertices: int, device: str = 'auto'):
        self.edges = edges
        self.num_vertices = num_vertices
        self.num_edges = len(edges)
        
        # 设置设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
    
    def infer_edge_probabilities(self, observations: np.ndarray, num_episodes: int = 1000, 
                               learning_rate: float = 0.1, verbose: bool = True) -> np.ndarray:
        """
        使用强化学习方法推断边概率（改进版：多种探索机制）
        """
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
        edge_indices = torch.tensor(self.edges, device=self.device)
        
        # 多起点策略：尝试多个不同的初始化
        num_starts = 5
        best_probs = None
        best_loss = float('inf')
        
        for start_idx in range(num_starts):
            if verbose:
                print(f"\n=== 起点 {start_idx + 1}/{num_starts} ===")
            
            # 使用不同的初始化策略
            if start_idx == 0:
                # 从观测数据直接计算初始猜测
                logits = self._smart_initialization(obs_tensor, edge_indices)
            elif start_idx == 1:
                # 偏向极端值的初始化
                logits = torch.randn(self.num_edges, device=self.device) * 3.0
            elif start_idx == 2:
                # 偏向低概率
                logits = torch.randn(self.num_edges, device=self.device) * 2.0 - 2.0
            elif start_idx == 3:
                # 偏向高概率
                logits = torch.randn(self.num_edges, device=self.device) * 2.0 + 2.0
            else:
                # 随机初始化
                logits = torch.randn(self.num_edges, device=self.device) * 2.0
            
            logits.requires_grad = True
            
            # 使用Adam优化器，更高的学习率
            optimizer = optim.Adam([logits], lr=learning_rate)
            
            # 模拟退火：温度参数
            initial_temp = 10.0
            final_temp = 0.1
            
            for episode in range(num_episodes):
                # 退火温度调度
                temp = final_temp + (initial_temp - final_temp) * (1 - episode / num_episodes) ** 2
                
                optimizer.zero_grad()
                
                # 添加探索噪声（Epsilon-greedy风格）
                epsilon = 0.3 * (1 - episode / num_episodes)  # 逐渐减小噪声
                noise = torch.randn_like(logits) * epsilon * temp
                noisy_logits = logits + noise
                
                # 计算当前边概率（使用温度调整）
                edge_probs = torch.sigmoid(noisy_logits / temp)
                
                # 计算损失（包含多个正则化项）
                nll_loss = self._calculate_loss_gpu(obs_tensor, edge_probs, edge_indices)
                
                # 差异化正则化：**强烈**鼓励概率值分散，避免全部趋向0.5
                variance_loss = -torch.var(edge_probs)  # 负方差，最小化即最大化方差
                variance_weight = 10.0  # 大幅增加！
                
                # L1正则化：鼓励稀疏性（一些边接近0或1）
                l1_loss = torch.mean(torch.abs(edge_probs - 0.5))  # 距离0.5的平均距离
                l1_weight = 5.0  # 大幅增加！
                
                # 二次惩罚：惩罚接近0.5的值
                midpoint_penalty = torch.mean((edge_probs - 0.5) ** 2)
                midpoint_weight = 3.0
                
                # 总损失 - 大幅降低NLL的权重！
                nll_weight = 1.0 / (1.0 + episode / 100.0)  # NLL权重逐渐降低
                total_loss = (nll_weight * nll_loss 
                            + variance_weight * variance_loss
                            - l1_weight * l1_loss
                            - midpoint_weight * midpoint_penalty)
                
                # 反向传播（只对原始logits）
                total_loss.backward()
                
                # 梯度裁剪，避免梯度爆炸
                torch.nn.utils.clip_grad_norm_([logits], max_norm=1.0)
                
                optimizer.step()
                
                # 强制重启机制：如果方差太小，强制添加大噪声
                if episode % 200 == 0 and episode > 0:
                    with torch.no_grad():
                        current_var = torch.var(edge_probs)
                        if current_var < 0.01:  # 方差太小，陷入局部最优
                            # 随机选择一半的边，添加大噪声
                            num_perturb = self.num_edges // 2
                            perturb_indices = torch.randperm(self.num_edges)[:num_perturb]
                            logits[perturb_indices] += torch.randn(num_perturb, device=self.device) * 3.0
                            if verbose:
                                print(f"  [重启] Episode {episode}: 方差过低({current_var:.4f})，强制扰动{num_perturb}条边")
                
                if verbose and episode % 100 == 0:
                    final_probs = torch.sigmoid(logits)
                    print(f"Episode {episode}, NLL: {nll_loss.item():.4f}, "
                          f"Total: {total_loss.item():.4f}, Var: {torch.var(final_probs).item():.4f}, "
                          f"Range: [{final_probs.min().item():.3f}, {final_probs.max().item():.3f}]")
            
            # 评估最终结果
            final_probs = torch.sigmoid(logits)
            final_loss = self._calculate_loss_gpu(obs_tensor, final_probs, edge_indices)
            
            if final_loss < best_loss:
                best_loss = final_loss
                best_probs = final_probs.detach().cpu().numpy()
                if verbose:
                    print(f"新的最佳损失: {best_loss.item():.4f}")
        
        return best_probs
    
    def _smart_initialization(self, obs_tensor: torch.Tensor, 
                             edge_indices: torch.Tensor) -> torch.Tensor:
        """基于观测数据的智能初始化"""
        # 计算每条边被激活的频率作为初始猜测
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 边激活频率
        edge_activation_freq = torch.mean((v1_states != v2_states).float(), dim=0)
        
        # 转换为logit，并添加噪声
        logits = torch.logit(torch.clamp(edge_activation_freq, 0.01, 0.99))
        logits += torch.randn_like(logits) * 0.5  # 添加噪声
        
        return logits
    
    def _calculate_loss_gpu(self, obs_tensor: torch.Tensor, edge_probs: torch.Tensor, 
                           edge_indices: torch.Tensor) -> torch.Tensor:
        """
        使用GPU计算损失函数（负对数似然）- 向量化版本
        """
        num_samples = obs_tensor.shape[0]
        
        # 向量化计算：获取所有边的两个顶点
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        # 获取所有样本在所有边的顶点状态
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 计算边是否被激活（两个顶点状态不同）
        edge_activated = (v1_states != v2_states).float()
        
        # 计算对数似然
        log_probs = edge_activated * torch.log(edge_probs + 1e-8) + \
                    (1 - edge_activated) * torch.log(1 - edge_probs + 1e-8)
        
        # 对所有边求和，然后对所有样本求平均
        total_log_prob = torch.sum(log_probs)
        
        # 返回负对数似然（最小化损失）
        return -total_log_prob / num_samples
