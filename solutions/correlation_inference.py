#!/usr/bin/env python3
"""
基于correlation库的推断方法
参考PPT中的相关性分析方法
"""

import numpy as np
from typing import List, Tuple


class CorrelationBasedInference:
    """
    基于correlation库的推断方法
    """
    
    def __init__(self, edges: List[Tuple[int, int]], num_vertices: int):
        self.edges = edges
        self.num_vertices = num_vertices
        self.num_edges = len(edges)
    
    def infer_edge_probabilities(self, observations: np.ndarray) -> np.ndarray:
        """
        使用基础相关性进行推断
        """
        # 计算两两相关性矩阵
        correlation_matrix = np.corrcoef(observations.T)
        
        # 初始化边概率
        edge_probabilities = np.zeros(self.num_edges)
        
        for edge_idx, (v1, v2) in enumerate(self.edges):
            # 获取两个顶点之间的相关性
            corr = correlation_matrix[v1, v2]
            
            if np.isnan(corr):
                edge_probabilities[edge_idx] = 0.5
            else:
                # 相关性为负表示经常状态相反，翻转概率高
                # 相关性为正表示经常状态相同，翻转概率低
                edge_probabilities[edge_idx] = max(0.01, min(0.99, (1 - corr) / 2))
        
        return edge_probabilities
    
    def advanced_correlation_inference(self, observations: np.ndarray) -> np.ndarray:
        """
        使用更高级的相关性分析方法
        改进的数值稳定性版本
        """
        # 计算期望值
        expectations = np.mean(observations, axis=0)
        
        # 计算两两期望值
        pairwise_expectations = np.zeros((self.num_vertices, self.num_vertices))
        for i in range(self.num_vertices):
            for j in range(self.num_vertices):
                pairwise_expectations[i, j] = np.mean(observations[:, i] * observations[:, j])
        
        edge_probabilities = np.zeros(self.num_edges)
        
        for edge_idx, (v1, v2) in enumerate(self.edges):
            xi = expectations[v1]
            xj = expectations[v2]
            xij = pairwise_expectations[v1, v2]
            
            # 改进的公式计算，增加数值稳定性
            # 使用更稳定的计算方法
            try:
                # 计算相关性
                corr = np.corrcoef(observations[:, v1], observations[:, v2])[0, 1]
                
                if np.isnan(corr):
                    # 如果相关性无法计算，使用基础方法
                    edge_probabilities[edge_idx] = max(0.01, min(0.99, 0.5))
                else:
                    # 使用改进的公式：p = (1 - corr) / 2，但加入更多约束
                    if corr > 0.8:
                        # 强正相关，翻转概率应该很低
                        edge_probabilities[edge_idx] = max(0.01, (1 - corr) / 2)
                    elif corr < -0.8:
                        # 强负相关，翻转概率应该很高
                        edge_probabilities[edge_idx] = min(0.99, (1 - corr) / 2)
                    else:
                        # 中等相关性，使用原始公式但增加稳定性
                        denominator = 1 - 2 * xi - 2 * xj + 4 * xij
                        numerator = xij - xi * xj
                        
                        if abs(denominator) < 1e-6:
                            # 分母太小，使用相关性方法
                            edge_probabilities[edge_idx] = max(0.01, min(0.99, (1 - corr) / 2))
                        else:
                            under_sqrt = 1 - 4 * numerator / denominator
                            if under_sqrt >= 0 and under_sqrt <= 1:
                                prob = 0.5 - 0.5 * np.sqrt(under_sqrt)
                                edge_probabilities[edge_idx] = max(0.01, min(0.99, prob))
                            else:
                                # 数值不稳定，回退到相关性方法
                                edge_probabilities[edge_idx] = max(0.01, min(0.99, (1 - corr) / 2))
                                
            except Exception:
                # 如果出现任何异常，使用基础相关性方法
                corr = np.corrcoef(observations[:, v1], observations[:, v2])[0, 1]
                if np.isnan(corr):
                    edge_probabilities[edge_idx] = 0.5
                else:
                    edge_probabilities[edge_idx] = max(0.01, min(0.99, (1 - corr) / 2))
        
        return edge_probabilities
