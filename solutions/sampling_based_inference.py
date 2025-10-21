#!/usr/bin/env python3
"""
基于采样匹配度的推断方法 - 全新激进方案
核心思想：
1. 从观测样本中随机抽取 n 个样本作为参考
2. 用当前预测概率生成 n 个样本
3. 计算两组样本的匹配率作为损失函数
4. n = int(2^N * match_ratio)，其中match_ratio是超参数（默认0.1）
"""

import numpy as np
import torch
import torch.optim as optim
from typing import List, Tuple


class SamplingBasedInference:
    """基于采样匹配度的推断"""
    
    def __init__(self, edges: List[Tuple[int, int]], num_vertices: int, device: str = 'auto'):
        self.edges = edges
        self.num_vertices = num_vertices
        self.num_edges = len(edges)
        
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
        
        # 预计算边索引张量
        self.edge_indices = torch.tensor(edges, device=self.device)
    
    def infer_edge_probabilities(self, observations: np.ndarray, 
                               num_iterations: int = 1000,
                               learning_rate: float = 0.5,
                               match_ratio: float = 0.1,
                               num_restarts: int = 5,
                               verbose: bool = True) -> np.ndarray:
        """
        使用采样匹配度优化边概率
        
        Args:
            observations: 观测数据 (num_samples, num_vertices)
            num_iterations: 迭代次数
            learning_rate: 学习率（需要更大，因为基于采样）
            match_ratio: 采样比例，n = int(2^N * match_ratio)
            num_restarts: 多起点数量
            verbose: 是否打印详细信息
        """
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
        num_obs_samples = observations.shape[0]
        
        # 计算每次采样的样本数量
        total_possible = 2 ** self.num_vertices
        n_samples = max(int(total_possible * match_ratio), 50)  # 至少50个样本
        n_samples = min(n_samples, 500)  # 最多500个样本
        
        if verbose:
            print(f"采样配置: 每次采样 {n_samples} 个样本 (总可能状态: {total_possible})")
            print(f"观测样本数量: {num_obs_samples}")
        
        best_probs = None
        best_match_score = -float('inf')
        
        for restart_idx in range(num_restarts):
            if verbose:
                print(f"\n=== 起点 {restart_idx + 1}/{num_restarts} ===")
            
            # 多样化初始化
            if restart_idx == 0:
                # 基于观测数据的智能初始化
                logits = self._smart_initialization(obs_tensor)
            else:
                # 随机初始化，范围逐渐扩大
                scale = 2.0 + restart_idx * 1.0
                logits = torch.randn(self.num_edges, device=self.device) * scale
            
            logits.requires_grad = True
            
            # 使用SGD而不是Adam，因为采样基于的梯度噪声大
            optimizer = optim.SGD([logits], lr=learning_rate, momentum=0.9)
            
            for iteration in range(num_iterations):
                optimizer.zero_grad()
                
                # 计算当前概率
                edge_probs = torch.sigmoid(logits)
                
                # 计算采样匹配损失（最关键的改进！）
                match_score = self._calculate_sampling_match_score(
                    obs_tensor, edge_probs, n_samples, num_obs_samples
                )
                
                # 正则化项（保持多样性）
                variance_reg = torch.var(edge_probs) * 2.0  # 鼓励方差
                diversity_reg = torch.mean(torch.abs(edge_probs - 0.5)) * 1.0  # 鼓励远离0.5
                
                # 总损失：最大化匹配分数 + 正则化
                # 注意：match_score越高越好，所以要最小化负的match_score
                loss = -match_score + variance_reg + diversity_reg
                
                # 反向传播
                loss.backward()
                
                # 梯度裁剪（采样梯度噪声大）
                torch.nn.utils.clip_grad_norm_([logits], max_norm=5.0)
                
                optimizer.step()
                
                # 强制重启机制
                if iteration % 200 == 0 and iteration > 0:
                    with torch.no_grad():
                        current_var = torch.var(edge_probs)
                        if current_var < 0.01:
                            # 方差太小，强制扰动
                            num_perturb = self.num_edges // 2
                            perturb_indices = torch.randperm(self.num_edges, device=self.device)[:num_perturb]
                            logits[perturb_indices] += torch.randn(num_perturb, device=self.device) * 3.0
                            if verbose:
                                print(f"  [重启] Iter {iteration}: 方差过低({current_var:.4f}), 扰动{num_perturb}条边")
                
                # 周期性大扰动
                if iteration % 100 == 0 and iteration > 0 and iteration < num_iterations * 0.7:
                    with torch.no_grad():
                        # 随机扰动20%的边
                        num_perturb = max(1, self.num_edges // 5)
                        perturb_indices = torch.randperm(self.num_edges, device=self.device)[:num_perturb]
                        logits[perturb_indices] += torch.randn(num_perturb, device=self.device) * 1.5
                
                if verbose and iteration % 100 == 0:
                    print(f"Iter {iteration:3d}, Match: {match_score.item():.4f}, "
                          f"Loss: {loss.item():.4f}, Var: {torch.var(edge_probs).item():.4f}, "
                          f"Range: [{edge_probs.min().item():.3f}, {edge_probs.max().item():.3f}]")
            
            # 评估最终结果
            with torch.no_grad():
                final_probs = torch.sigmoid(logits)
                final_score = self._calculate_sampling_match_score(
                    obs_tensor, final_probs, n_samples * 2, num_obs_samples  # 用更多样本评估
                )
                
                if final_score > best_match_score:
                    best_match_score = final_score
                    best_probs = final_probs.cpu().numpy()
                    if verbose:
                        print(f"新的最佳匹配分数: {best_match_score:.4f}")
        
        return best_probs
    
    def _calculate_sampling_match_score(self, obs_tensor: torch.Tensor, 
                                       edge_probs: torch.Tensor,
                                       n_samples: int,
                                       num_obs_samples: int) -> torch.Tensor:
        """
        计算采样匹配分数
        
        策略：
        1. 从观测样本中随机抽取 n_samples 个
        2. 用当前概率生成 n_samples 个样本
        3. 计算匹配率（完全匹配的样本数 / n_samples）
        4. 同时计算汉明距离作为软匹配
        """
        # 从观测样本中随机抽取
        sample_indices = torch.randperm(num_obs_samples, device=self.device)[:n_samples]
        reference_samples = obs_tensor[sample_indices]  # (n_samples, num_vertices)
        
        # 用当前概率生成样本
        generated_samples = self._generate_samples(edge_probs, n_samples)  # (n_samples, num_vertices)
        
        # 方法1：完全匹配率（太严格，可能为0）
        # exact_matches = torch.all(reference_samples == generated_samples, dim=1).float()
        # exact_match_rate = torch.mean(exact_matches)
        
        # 方法2：平均汉明相似度（更平滑）
        hamming_similarity = 1.0 - torch.mean(
            torch.abs(reference_samples - generated_samples), dim=1
        )
        avg_similarity = torch.mean(hamming_similarity)
        
        # 方法3：集合重叠度（查看有多少生成样本在观测集合中）
        # 这需要转换为哈希，较复杂，先用汉明相似度
        
        # 方法4：统计特征匹配
        # 比较两组样本的均值和方差
        ref_mean = torch.mean(reference_samples, dim=0)  # (num_vertices,)
        gen_mean = torch.mean(generated_samples, dim=0)  # (num_vertices,)
        mean_similarity = 1.0 - torch.mean(torch.abs(ref_mean - gen_mean))
        
        # 综合分数
        score = 0.7 * avg_similarity + 0.3 * mean_similarity
        
        return score
    
    def _generate_samples(self, edge_probs: torch.Tensor, n_samples: int) -> torch.Tensor:
        """
        根据边概率生成样本
        
        Args:
            edge_probs: 边概率 (num_edges,)
            n_samples: 生成样本数量
            
        Returns:
            samples: (n_samples, num_vertices)
        """
        samples = torch.zeros((n_samples, self.num_vertices), 
                            dtype=torch.float32, device=self.device)
        
        # 对每条边进行采样
        edge_flips = torch.bernoulli(edge_probs.unsqueeze(0).expand(n_samples, -1))  # (n_samples, num_edges)
        
        # 应用边翻转到顶点状态
        v1_indices = self.edge_indices[:, 0]  # (num_edges,)
        v2_indices = self.edge_indices[:, 1]  # (num_edges,)
        
        for sample_idx in range(n_samples):
            vertex_state = torch.zeros(self.num_vertices, device=self.device)
            for edge_idx in range(self.num_edges):
                if edge_flips[sample_idx, edge_idx] > 0.5:
                    v1, v2 = v1_indices[edge_idx], v2_indices[edge_idx]
                    vertex_state[v1] = 1 - vertex_state[v1]
                    vertex_state[v2] = 1 - vertex_state[v2]
            samples[sample_idx] = vertex_state
        
        return samples
    
    def _smart_initialization(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        """基于观测数据的智能初始化"""
        v1_indices = self.edge_indices[:, 0]
        v2_indices = self.edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 边激活频率
        edge_activation_freq = torch.mean((v1_states != v2_states).float(), dim=0)
        
        # 转换为logit，并添加大噪声
        logits = torch.logit(torch.clamp(edge_activation_freq, 0.01, 0.99))
        logits += torch.randn_like(logits) * 2.0  # 大噪声
        
        return logits


class HybridSamplingInference:
    """
    混合方法：结合NLL和采样匹配
    在早期用NLL快速收敛，后期用采样匹配精调
    """
    
    def __init__(self, edges: List[Tuple[int, int]], num_vertices: int, device: str = 'auto'):
        self.edges = edges
        self.num_vertices = num_vertices
        self.num_edges = len(edges)
        
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"使用设备: {self.device}")
        self.edge_indices = torch.tensor(edges, device=self.device)
    
    def infer_edge_probabilities(self, observations: np.ndarray,
                               num_iterations: int = 1000,
                               learning_rate: float = 0.3,
                               match_ratio: float = 0.1,
                               num_restarts: int = 3,
                               verbose: bool = True) -> np.ndarray:
        """混合优化策略"""
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
        num_obs_samples = observations.shape[0]
        
        total_possible = 2 ** self.num_vertices
        n_samples = max(int(total_possible * match_ratio), 50)
        n_samples = min(n_samples, 500)
        
        if verbose:
            print(f"混合策略: NLL阶段({num_iterations//3}轮) + 采样阶段({2*num_iterations//3}轮)")
            print(f"每次采样 {n_samples} 个样本")
        
        best_probs = None
        best_score = -float('inf')
        
        for restart_idx in range(num_restarts):
            if verbose:
                print(f"\n=== 起点 {restart_idx + 1}/{num_restarts} ===")
            
            # 初始化
            if restart_idx == 0:
                logits = self._smart_initialization(obs_tensor)
            else:
                logits = torch.randn(self.num_edges, device=self.device) * (2.0 + restart_idx)
            
            logits.requires_grad = True
            optimizer = optim.Adam([logits], lr=learning_rate)
            
            phase1_iters = num_iterations // 3
            phase2_iters = num_iterations - phase1_iters
            
            # 阶段1：NLL快速收敛
            if verbose:
                print("阶段1: NLL优化（快速收敛）")
            
            for iteration in range(phase1_iters):
                optimizer.zero_grad()
                
                edge_probs = torch.sigmoid(logits)
                
                # NLL损失
                nll_loss = self._calculate_nll_loss(obs_tensor, edge_probs)
                
                # 强正则化
                variance_reg = -torch.var(edge_probs) * 15.0
                diversity_reg = -torch.mean(torch.abs(edge_probs - 0.5)) * 8.0
                
                total_loss = nll_loss + variance_reg + diversity_reg
                
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([logits], max_norm=3.0)
                optimizer.step()
                
                # 添加噪声
                with torch.no_grad():
                    if iteration < phase1_iters * 0.8:
                        noise_scale = 1.0 * (1 - iteration / phase1_iters)
                        logits += torch.randn_like(logits) * noise_scale
                
                if verbose and iteration % 50 == 0:
                    print(f"  P1-Iter {iteration:3d}, NLL: {nll_loss.item():.4f}, "
                          f"Var: {torch.var(edge_probs).item():.4f}, "
                          f"Range: [{edge_probs.min().item():.3f}, {edge_probs.max().item():.3f}]")
            
            # 阶段2：采样匹配精调
            if verbose:
                print("\n阶段2: 采样匹配优化（精调）")
            
            # 切换到SGD（更适合噪声梯度）
            optimizer = optim.SGD([logits], lr=learning_rate * 2, momentum=0.9)
            
            for iteration in range(phase2_iters):
                optimizer.zero_grad()
                
                edge_probs = torch.sigmoid(logits)
                
                # 采样匹配分数
                match_score = self._calculate_sampling_match_score(
                    obs_tensor, edge_probs, n_samples, num_obs_samples
                )
                
                # 轻正则化
                variance_reg = torch.var(edge_probs) * 3.0
                diversity_reg = torch.mean(torch.abs(edge_probs - 0.5)) * 2.0
                
                loss = -match_score + variance_reg + diversity_reg
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_([logits], max_norm=5.0)
                optimizer.step()
                
                # 大噪声探索
                with torch.no_grad():
                    if iteration % 50 == 0 and iteration < phase2_iters * 0.7:
                        num_perturb = max(1, self.num_edges // 4)
                        perturb_indices = torch.randperm(self.num_edges, device=self.device)[:num_perturb]
                        logits[perturb_indices] += torch.randn(num_perturb, device=self.device) * 2.0
                
                if verbose and iteration % 50 == 0:
                    print(f"  P2-Iter {iteration:3d}, Match: {match_score.item():.4f}, "
                          f"Var: {torch.var(edge_probs).item():.4f}, "
                          f"Range: [{edge_probs.min().item():.3f}, {edge_probs.max().item():.3f}]")
            
            # 最终评估
            with torch.no_grad():
                final_probs = torch.sigmoid(logits)
                final_score = self._calculate_sampling_match_score(
                    obs_tensor, final_probs, n_samples * 2, num_obs_samples
                )
                
                if final_score > best_score:
                    best_score = final_score
                    best_probs = final_probs.cpu().numpy()
                    if verbose:
                        print(f"新的最佳匹配分数: {best_score:.4f}")
        
        return best_probs
    
    def _calculate_nll_loss(self, obs_tensor: torch.Tensor, 
                           edge_probs: torch.Tensor) -> torch.Tensor:
        """计算NLL损失"""
        v1_indices = self.edge_indices[:, 0]
        v2_indices = self.edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        edge_activated = (v1_states != v2_states).float()
        
        log_probs = edge_activated * torch.log(edge_probs + 1e-8) + \
                    (1 - edge_activated) * torch.log(1 - edge_probs + 1e-8)
        
        return -torch.mean(log_probs)
    
    def _calculate_sampling_match_score(self, obs_tensor: torch.Tensor,
                                       edge_probs: torch.Tensor,
                                       n_samples: int,
                                       num_obs_samples: int) -> torch.Tensor:
        """计算采样匹配分数"""
        sample_indices = torch.randperm(num_obs_samples, device=self.device)[:n_samples]
        reference_samples = obs_tensor[sample_indices]
        
        generated_samples = self._generate_samples(edge_probs, n_samples)
        
        hamming_similarity = 1.0 - torch.mean(
            torch.abs(reference_samples - generated_samples), dim=1
        )
        avg_similarity = torch.mean(hamming_similarity)
        
        ref_mean = torch.mean(reference_samples, dim=0)
        gen_mean = torch.mean(generated_samples, dim=0)
        mean_similarity = 1.0 - torch.mean(torch.abs(ref_mean - gen_mean))
        
        score = 0.7 * avg_similarity + 0.3 * mean_similarity
        
        return score
    
    def _generate_samples(self, edge_probs: torch.Tensor, n_samples: int) -> torch.Tensor:
        """生成样本"""
        samples = torch.zeros((n_samples, self.num_vertices),
                            dtype=torch.float32, device=self.device)
        
        edge_flips = torch.bernoulli(edge_probs.unsqueeze(0).expand(n_samples, -1))
        
        v1_indices = self.edge_indices[:, 0]
        v2_indices = self.edge_indices[:, 1]
        
        for sample_idx in range(n_samples):
            vertex_state = torch.zeros(self.num_vertices, device=self.device)
            for edge_idx in range(self.num_edges):
                if edge_flips[sample_idx, edge_idx] > 0.5:
                    v1, v2 = v1_indices[edge_idx], v2_indices[edge_idx]
                    vertex_state[v1] = 1 - vertex_state[v1]
                    vertex_state[v2] = 1 - vertex_state[v2]
            samples[sample_idx] = vertex_state
        
        return samples
    
    def _smart_initialization(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        """智能初始化"""
        v1_indices = self.edge_indices[:, 0]
        v2_indices = self.edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        edge_activation_freq = torch.mean((v1_states != v2_states).float(), dim=0)
        
        logits = torch.logit(torch.clamp(edge_activation_freq, 0.01, 0.99))
        logits += torch.randn_like(logits) * 2.0
        
        return logits

