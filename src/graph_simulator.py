#!/usr/bin/env python3
import numpy as np
from typing import List, Tuple


class GraphFlipSimulator:
    """
    图翻转模拟器
    """
    
    def __init__(self, edges: List[Tuple[int, int]], num_vertices: int):
        """
        Args:
            edges: 边的列表，每个边是一个(vertex1, vertex2)的元组
            num_vertices: 顶点数量
        """
        self.edges = edges
        self.num_vertices = num_vertices
        self.num_edges = len(edges)
        
        # 创建邻接表
        self.adjacency = [[] for _ in range(num_vertices)]
        for i, (v1, v2) in enumerate(edges):
            self.adjacency[v1].append((v2, i))  # (neighbor, edge_index)
            self.adjacency[v2].append((v1, i))  # (neighbor, edge_index)
    
    def simulate_flips(self, edge_probabilities: np.ndarray, num_samples: int) -> np.ndarray:
        """
        Args:
            edge_probabilities: 每条边的翻转概率，长度为num_edges
            num_samples: 生成样本数量
            
        Returns:
            observations: shape (num_samples, num_vertices) 的观测数据
        """
        if edge_probabilities.shape[0] != self.num_edges:
            raise ValueError(
                f"edge_probabilities length ({edge_probabilities.shape[0]}) does not match number of edges ({self.num_edges})."
            )
        observations = np.zeros((num_samples, self.num_vertices), dtype=int)
        
        for sample_idx in range(num_samples):
            # 初始化所有顶点为0
            vertex_states = np.zeros(self.num_vertices, dtype=int)
            # 对每条边进行翻转判断
            for edge_idx, (v1, v2) in enumerate(self.edges):
                # 根据概率决定是否翻转这条边
                if np.random.random() < edge_probabilities[edge_idx]:
                    # 翻转：两个顶点都进行XOR 1
                    vertex_states[v1] ^= 1
                    vertex_states[v2] ^= 1
            observations[sample_idx] = vertex_states
        return observations
    
    def calculate_sampling_distance_metric(self, true_probabilities: np.ndarray, 
                                        inferred_probabilities: np.ndarray, 
                                        n_samples: int = 1000) -> float:
        """
        计算基于采样的节点值平均距离差距衡量指标
        
        Args:
            true_probabilities: 真实边概率分布A
            inferred_probabilities: 推断边概率分布B  
            n_samples: 采样次数
            
        Returns:
            average_distance: 两组采样结果中节点值的平均距离差距
        """
        if true_probabilities.shape[0] != self.num_edges or inferred_probabilities.shape[0] != self.num_edges:
            raise ValueError("概率分布长度必须与边数匹配")
        
        # 使用真实概率分布进行n次采样
        true_samples = self.simulate_flips(true_probabilities, n_samples)
        
        # 使用推断概率分布进行n次采样
        inferred_samples = self.simulate_flips(inferred_probabilities, n_samples)
        
        # 计算两组采样结果中节点值的平均距离差距
        # 使用L1距离（曼哈顿距离）计算每个样本的节点值差异
        sample_distances = np.mean(np.abs(true_samples - inferred_samples), axis=1)
        average_distance = np.mean(sample_distances)
        
        return average_distance
    
    def calculate_exact_match_metric(self, true_probabilities: np.ndarray, 
                                   inferred_probabilities: np.ndarray, 
                                   n_samples: int = 1000) -> float:
        """
        计算完全匹配次数衡量指标
        
        Args:
            true_probabilities: 真实边概率分布A
            inferred_probabilities: 推断边概率分布B  
            n_samples: 采样次数
            
        Returns:
            exact_match_ratio: 完全匹配的样本比例 (0-1之间)
        """
        if true_probabilities.shape[0] != self.num_edges or inferred_probabilities.shape[0] != self.num_edges:
            raise ValueError("概率分布长度必须与边数匹配")
        
        # 使用真实概率分布进行n次采样
        true_samples = self.simulate_flips(true_probabilities, n_samples)
        
        # 使用推断概率分布进行n次采样
        inferred_samples = self.simulate_flips(inferred_probabilities, n_samples)
        
        # 计算完全匹配的次数
        # 比较A的n次采样和B的n次采样中，有多少个样本是相同的
        exact_matches = 0
        for true_sample in true_samples:
            for inferred_sample in inferred_samples:
                if np.array_equal(true_sample, inferred_sample):
                    exact_matches += 1
                    break  # 找到一个匹配就跳出内层循环
        
        # 返回匹配比例（相对于A的样本数）
        exact_match_ratio = exact_matches / n_samples
        
        return exact_match_ratio
    


def create_test_graph():
    edges = [
        (0, 1),   # Edge 0
        (0, 5),   # Edge 1  
        (1, 2),   # Edge 2
        (2, 5),   # Edge 3
        (2, 6),   # Edge 4
        (5, 8),   # Edge 5
        (6, 8),   # Edge 6
        (6, 9),   # Edge 7
        (3, 6),   # Edge 8
        (4, 6),   # Edge 9
        (4, 7),   # Edge 10

        (1, 5),   # Edge 11
        (0, 2),   # Edge 12
        (0, 8),   # Edge 13
        (3, 9),   # Edge 14
        (5, 9),   # Edge 15
        (3, 7),   # Edge 16
        (4, 8),   # Edge 17
        (4, 9),   # Edge 18
        (7, 8),   # Edge 19
        (7, 9)    # Edge 20
    ]
    
    return edges, 10
