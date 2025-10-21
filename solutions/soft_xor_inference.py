#!/usr/bin/env python3
"""
基于Soft-XOR的梯度下降推断方法 - 大胆改进版
引入多种噪声和探索机制：
1. 遗传算法风格的变异
2. 粒子群优化
3. 多起点优化
4. 自适应噪声注入
5. 混合优化策略
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple


class SoftXORGradientInference:
    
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
    
    def infer_edge_probabilities(self, observations: np.ndarray, num_iterations: int = 1000, 
                              learning_rate: float = 0.05, verbose: bool = True) -> np.ndarray:
        """
        使用soft-XOR和混合优化进行推断（改进版：粒子群+梯度下降）
        """
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
        edge_indices = torch.tensor(self.edges, device=self.device)
        
        # 粒子群优化：使用多个粒子
        num_particles = 10
        particles = []
        velocities = []
        personal_best_positions = []
        personal_best_losses = []
        
        # 初始化粒子
        for i in range(num_particles):
            if i == 0:
                # 第一个粒子：基于观测数据的智能初始化
                logits = self._smart_initialization(obs_tensor, edge_indices)
            else:
                # 其他粒子：随机初始化，范围更广
                logits = torch.randn(self.num_edges, device=self.device) * (3.0 + i * 0.5)
            
            logits.requires_grad = True
            particles.append(logits)
            velocities.append(torch.zeros_like(logits))
            personal_best_positions.append(logits.clone().detach())
            
            # 计算初始损失
            edge_probs = torch.sigmoid(logits)
            loss = self._calculate_loss_gpu(obs_tensor, edge_probs, edge_indices)
            personal_best_losses.append(loss.item())
        
        # 全局最优
        global_best_idx = np.argmin(personal_best_losses)
        global_best_position = personal_best_positions[global_best_idx].clone()
        global_best_loss = personal_best_losses[global_best_idx]
        
        # 为每个粒子创建优化器
        optimizers = [optim.Adam([p], lr=learning_rate) for p in particles]
        
        # PSO参数
        w = 0.7  # 惯性权重
        c1 = 1.5  # 个体学习因子
        c2 = 1.5  # 社会学习因子
        
        for iteration in range(num_iterations):
            # 动态调整参数
            w_dynamic = 0.9 - 0.5 * (iteration / num_iterations)  # 惯性逐渐减小
            noise_scale = 0.5 * (1 - iteration / num_iterations) ** 2  # 噪声逐渐减小
            
            for particle_idx in range(num_particles):
                logits = particles[particle_idx]
                optimizer = optimizers[particle_idx]
                
                optimizer.zero_grad()
                
                # 添加粒子群优化的速度更新
                r1 = torch.rand(self.num_edges, device=self.device)
                r2 = torch.rand(self.num_edges, device=self.device)
                
                with torch.no_grad():
                    # 更新速度
                    cognitive = c1 * r1 * (personal_best_positions[particle_idx] - logits)
                    social = c2 * r2 * (global_best_position - logits)
                    velocities[particle_idx] = (w_dynamic * velocities[particle_idx] + 
                                               cognitive + social)
                    
                    # 限制速度
                    velocities[particle_idx] = torch.clamp(velocities[particle_idx], -2.0, 2.0)
                
                # 计算损失（带梯度）
                edge_probs = torch.sigmoid(logits)
                nll_loss = self._calculate_loss_gpu(obs_tensor, edge_probs, edge_indices)
                
                # 添加正则化项 - **激进版本**
                # 1. 方差正则化：**强烈**鼓励概率分散
                variance_reg = -torch.var(edge_probs) * 15.0  # 大幅增加！
                
                # 2. 距离0.5的距离：鼓励极端值
                distance_reg = -torch.mean(torch.abs(edge_probs - 0.5)) * 8.0  # 大幅增加！
                
                # 3. 四次方惩罚：强烈惩罚接近0.5的值
                midpoint_penalty = -torch.mean((edge_probs - 0.5) ** 4) * 10.0
                
                # 降低NLL权重
                nll_weight = 1.0 / (1.0 + iteration / 200.0)
                
                total_loss = nll_weight * nll_loss + variance_reg + distance_reg + midpoint_penalty
                
                # 梯度下降
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([logits], max_norm=2.0)
                optimizer.step()
                
                # 应用PSO速度（混合策略）
                with torch.no_grad():
                    logits.add_(velocities[particle_idx] * 0.1)  # PSO步长
                    
                    # 添加自适应噪声
                    if iteration < num_iterations * 0.7:  # 前70%的迭代添加噪声
                        noise = torch.randn_like(logits) * noise_scale
                        logits.add_(noise)
                
                # 强制重启：如果粒子方差太小
                if iteration % 150 == 0 and iteration > 0:
                    current_probs = torch.sigmoid(logits)
                    current_var = torch.var(current_probs)
                    if current_var < 0.02:  # 陷入局部最优
                        with torch.no_grad():
                            # 大幅扰动
                            logits.add_(torch.randn_like(logits) * 4.0)
                
                # 更新个人最优
                current_probs = torch.sigmoid(logits)
                current_loss = self._calculate_loss_gpu(obs_tensor, current_probs, edge_indices).item()
                
                if current_loss < personal_best_losses[particle_idx]:
                    personal_best_losses[particle_idx] = current_loss
                    personal_best_positions[particle_idx] = logits.clone().detach()
                    
                    # 更新全局最优
                    if current_loss < global_best_loss:
                        global_best_loss = current_loss
                        global_best_position = logits.clone().detach()
                        if verbose and iteration % 100 == 0:
                            print(f"  粒子{particle_idx}找到新的全局最优: {global_best_loss:.4f}")
            
            if verbose and iteration % 100 == 0:
                best_probs = torch.sigmoid(global_best_position)
                print(f"Iteration {iteration}, 全局最优Loss: {global_best_loss:.4f}, "
                      f"Var: {torch.var(best_probs).item():.4f}, "
                      f"Range: [{best_probs.min().item():.3f}, {best_probs.max().item():.3f}]")
        
        # 返回全局最优解
        final_probs = torch.sigmoid(global_best_position)
        return final_probs.cpu().numpy()
    
    def _smart_initialization(self, obs_tensor: torch.Tensor, 
                             edge_indices: torch.Tensor) -> torch.Tensor:
        """基于观测数据的智能初始化"""
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 边激活频率
        edge_activation_freq = torch.mean((v1_states != v2_states).float(), dim=0)
        
        # 转换为logit，并添加较大噪声
        logits = torch.logit(torch.clamp(edge_activation_freq, 0.01, 0.99))
        logits += torch.randn_like(logits) * 1.0  # 较大噪声
        
        return logits
    
    def _calculate_loss_gpu(self, obs_tensor: torch.Tensor, edge_probs: torch.Tensor, 
                           edge_indices: torch.Tensor) -> torch.Tensor:
        """使用GPU计算损失函数（交叉熵损失）- 向量化版本"""
        num_samples = obs_tensor.shape[0]
        
        # 向量化计算：获取所有边的两个顶点
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        # 获取所有样本在所有边的顶点状态
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 计算边是否被激活（两个顶点状态不同）
        edge_activated = (v1_states != v2_states).float()
        
        # 计算交叉熵损失
        loss = edge_activated * (-torch.log(edge_probs + 1e-8)) + \
               (1 - edge_activated) * (-torch.log(1 - edge_probs + 1e-8))
        
        # 对所有边和所有样本求平均
        return torch.mean(loss)


class StableSoftXORGradientInference:
    """
    稳定的基于soft-XOR的梯度下降推断方法 - 大胆改进版
    使用遗传算法+梯度下降的混合策略
    """
    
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
    
    def infer_edge_probabilities(self, observations: np.ndarray, 
                              num_iterations: int = 1000, 
                              learning_rate: float = 0.05,
                              verbose: bool = True) -> np.ndarray:
        """
        使用遗传算法+梯度下降混合策略进行推断
        """
        obs_tensor = torch.tensor(observations, dtype=torch.float32, device=self.device)
        edge_indices = torch.tensor(self.edges, device=self.device)
        
        # 遗传算法参数
        population_size = 20
        elite_size = 4
        mutation_rate = 0.3
        
        # 初始化种群
        population = []
        for i in range(population_size):
            if i == 0:
                # 智能初始化
                logits = self._smart_initialization(obs_tensor, edge_indices)
            else:
                # 多样化初始化
                scale = 2.0 + (i % 5) * 0.5
                bias = ((i // 5) - 2) * 1.0
                logits = torch.randn(self.num_edges, device=self.device) * scale + bias
            
            logits.requires_grad = True
            population.append(logits)
        
        # 为每个个体创建优化器
        optimizers = [optim.Adam([ind], lr=learning_rate) for ind in population]
        
        # 进化循环
        generation = 0
        num_generations = num_iterations // 50  # 每50次迭代为一代
        iterations_per_generation = 50
        
        best_individual = None
        best_fitness = float('inf')
        
        for gen in range(num_generations):
            # 每代内进行梯度下降优化
            for it in range(iterations_per_generation):
                for idx, (individual, optimizer) in enumerate(zip(population, optimizers)):
                    optimizer.zero_grad()
                    
                    # 计算适应度（损失）
                    edge_probs = torch.sigmoid(individual)
                    
                    # 主损失：负对数似然
                    nll_loss = self._calculate_nll_loss(obs_tensor, edge_probs, edge_indices)
                    
                    # 正则化项 - **极度激进**
                    # 1. 强烈鼓励概率分散
                    variance_penalty = -torch.var(edge_probs) * 20.0  # 极大增加！
                    
                    # 2. 鼓励极端值（远离0.5）
                    extremity_bonus = -torch.mean(torch.abs(edge_probs - 0.5)) * 10.0  # 极大增加！
                    
                    # 3. 惩罚中间值
                    midpoint_penalty = -torch.mean((edge_probs - 0.5) ** 4) * 15.0
                    
                    # 降低NLL权重
                    progress = (gen * iterations_per_generation + it) / (num_generations * iterations_per_generation)
                    nll_weight = 1.0 / (1.0 + progress * 5.0)  # 快速降低NLL权重
                    
                    total_loss = nll_weight * nll_loss + variance_penalty + extremity_bonus + midpoint_penalty
                    
                    # 梯度下降
                    total_loss.backward()
                    torch.nn.utils.clip_grad_norm_([individual], max_norm=3.0)
                    optimizer.step()
                    
                    # 添加随机扰动（模拟退火风格）
                    with torch.no_grad():
                        if it < iterations_per_generation * 0.8:  # 80%的时间添加噪声
                            temp = 1.0 - (gen * iterations_per_generation + it) / (num_generations * iterations_per_generation)
                            noise = torch.randn_like(individual) * mutation_rate * temp * 2.0  # 增加噪声强度
                            individual.add_(noise)
                        
                        # 强制重启：如果方差太小
                        if it % 25 == 0 and it > 0:
                            current_var = torch.var(edge_probs)
                            if current_var < 0.02:
                                # 大幅扰动一半的边
                                num_perturb = self.num_edges // 2
                                perturb_indices = torch.randperm(self.num_edges, device=self.device)[:num_perturb]
                                individual[perturb_indices] += torch.randn(num_perturb, device=self.device) * 5.0
            
            # 评估适应度
            fitness_scores = []
            for individual in population:
                with torch.no_grad():
                    edge_probs = torch.sigmoid(individual)
                    fitness = self._calculate_nll_loss(obs_tensor, edge_probs, edge_indices).item()
                    fitness_scores.append(fitness)
            
            # 找到最佳个体
            best_idx = np.argmin(fitness_scores)
            if fitness_scores[best_idx] < best_fitness:
                best_fitness = fitness_scores[best_idx]
                best_individual = population[best_idx].clone().detach()
            
            # 遗传算法：选择、交叉、变异
            # 1. 选择精英
            elite_indices = np.argsort(fitness_scores)[:elite_size]
            elites = [population[i].clone().detach() for i in elite_indices]
            
            # 2. 生成新种群
            new_population = []
            new_optimizers = []
            
            # 保留精英
            for elite in elites:
                elite_copy = elite.clone()
                elite_copy.requires_grad = True
                new_population.append(elite_copy)
                new_optimizers.append(optim.Adam([elite_copy], lr=learning_rate))
            
            # 通过交叉和变异生成新个体
            while len(new_population) < population_size:
                # 轮盘赌选择（适应度越低越好）
                fitness_array = np.array(fitness_scores)
                # 转换为概率（适应度越低，概率越高）
                probs = 1.0 / (fitness_array + 1e-8)
                probs = probs / np.sum(probs)
                
                # 选择两个父代
                parent_indices = np.random.choice(population_size, size=2, p=probs)
                parent1 = population[parent_indices[0]]
                parent2 = population[parent_indices[1]]
                
                # 交叉
                with torch.no_grad():
                    # 均匀交叉
                    mask = torch.rand(self.num_edges, device=self.device) > 0.5
                    child = torch.where(mask, parent1, parent2).clone()
                    
                    # 变异
                    mutation_mask = torch.rand(self.num_edges, device=self.device) < mutation_rate
                    mutations = torch.randn(self.num_edges, device=self.device) * 2.0
                    child = torch.where(mutation_mask, child + mutations, child)
                    
                    child.requires_grad = True
                
                new_population.append(child)
                new_optimizers.append(optim.Adam([child], lr=learning_rate))
            
            population = new_population
            optimizers = new_optimizers
            
            if verbose and gen % 5 == 0:
                best_probs = torch.sigmoid(best_individual)
                print(f"Generation {gen}/{num_generations}, 最佳Fitness: {best_fitness:.4f}, "
                      f"Var: {torch.var(best_probs).item():.4f}, "
                      f"Range: [{best_probs.min().item():.3f}, {best_probs.max().item():.3f}]")
        
        # 返回最佳个体
        final_probs = torch.sigmoid(best_individual)
        return final_probs.cpu().numpy()
    
    def _smart_initialization(self, obs_tensor: torch.Tensor, 
                             edge_indices: torch.Tensor) -> torch.Tensor:
        """基于观测数据的智能初始化"""
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        # 边激活频率
        edge_activation_freq = torch.mean((v1_states != v2_states).float(), dim=0)
        
        # 转换为logit，并添加较大噪声
        logits = torch.logit(torch.clamp(edge_activation_freq, 0.01, 0.99))
        logits += torch.randn_like(logits) * 1.5
        
        return logits
    
    def _calculate_nll_loss(self, obs_tensor: torch.Tensor, edge_probs: torch.Tensor,
                           edge_indices: torch.Tensor) -> torch.Tensor:
        """计算负对数似然损失"""
        v1_indices = edge_indices[:, 0]
        v2_indices = edge_indices[:, 1]
        
        v1_states = obs_tensor[:, v1_indices]
        v2_states = obs_tensor[:, v2_indices]
        
        edge_activated = (v1_states != v2_states).float()
        
        log_probs = edge_activated * torch.log(edge_probs + 1e-8) + \
                    (1 - edge_activated) * torch.log(1 - edge_probs + 1e-8)
        
        return -torch.mean(log_probs)
