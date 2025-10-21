import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from typing import Dict, Any

def visualize_results(test_data: Dict[str, Any], results: Dict[str, Any]):
    """
    可视化所有结果 - 多个子图拼在一起显示
    """
    
    edges = test_data['edges']
    num_vertices = test_data['num_vertices']
    
    # 创建图结构
    G = nx.Graph()
    G.add_nodes_from(range(num_vertices))
    G.add_edges_from(edges)
    
    # 计算布局（所有子图使用相同的布局）
    pos = nx.spring_layout(G, seed=42)
    
    # 准备要显示的结果 - 统一使用红色主题
    plot_data = [
        (results['true'], "真实概率", 'Reds'),
        (results.get('correlation'), "基础相关性推断", 'Reds'),
        (results.get('correlation_advanced'), "高级相关性推断", 'Reds'),
        (results.get('rl'), "强化学习推断", 'Reds'),
        (results.get('soft_xor'), "Soft-XOR推断", 'Reds'),
        (results.get('stable_soft_xor'), "稳定Soft-XOR推断", 'Reds')
    ]
    
    # 过滤掉None值
    plot_data = [(probs, title, cmap) for probs, title, cmap in plot_data if probs is not None]
    
    # 计算子图布局
    n_plots = len(plot_data)
    if n_plots <= 2:
        rows, cols = 1, n_plots
    elif n_plots <= 4:
        rows, cols = 2, 2
    else:
        rows, cols = 2, 3
    
    # 创建大图
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    if n_plots == 1:
        axes = [axes]
    elif rows == 1:
        axes = axes if isinstance(axes, list) else [axes]
    else:
        axes = axes.flatten()
    
    # 绘制每个子图
    for i, (probs, title, cmap) in enumerate(plot_data):
        ax = axes[i]
        
        # 确保概率值在0-1范围内
        probs_clipped = np.clip(probs, 0.0, 1.0)
        
        # 绘制顶点
        nx.draw_networkx_nodes(G, pos, node_color='lightblue', node_size=300, 
                              alpha=0.8, ax=ax)
        
        # 绘制边，用颜色表示概率 - 使用全局0-1范围的颜色映射
        if len(probs_clipped) > 0:
            # 创建边到概率和颜色的映射字典（处理边的方向性）
            edge_prob_map = {}
            edge_color_map = {}
            
            for j, edge in enumerate(edges):
                # 直接使用概率值（已经在0-1范围内）作为颜色映射
                prob = probs_clipped[j]
                color = plt.cm.get_cmap(cmap)(prob)  # 0-1直接映射到颜色
                
                # NetworkX的无向图会自动处理边的方向，存储两个方向
                edge_prob_map[edge] = prob
                edge_prob_map[(edge[1], edge[0])] = prob  # 反向
                
                edge_color_map[edge] = color
                edge_color_map[(edge[1], edge[0])] = color  # 反向
            
            
            # 按照图中边的顺序获取颜色
            edge_colors = [edge_color_map[edge] for edge in G.edges()]
        else:
            edge_colors = ['red'] * len(edges)
            edge_prob_map = {}
        
        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=3, 
                              alpha=0.7, ax=ax)
        
        # 添加顶点标签
        nx.draw_networkx_labels(G, pos, font_size=14, font_weight='bold', ax=ax)
        
        # 添加边标签（显示概率）- 使用映射确保一致性
        edge_labels = {}
        for edge in G.edges():
            if edge in edge_prob_map:
                edge_labels[edge] = f'{edge_prob_map[edge]:.3f}'
            else:
                edge_labels[edge] = 'N/A'
        nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=8, ax=ax)
        
        # 设置标题
        ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
        ax.axis('off')
    
    # 隐藏多余的子图
    for i in range(n_plots, len(axes)):
        axes[i].set_visible(False)
    
    # 添加统一的颜色条
    if n_plots > 0:
        # 调整颜色条位置，避免遮挡子图
        cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])  # 向左移动，避免遮挡
        sm = plt.cm.ScalarMappable(cmap='Reds', norm=plt.Normalize(vmin=0, vmax=1))
        sm.set_array([])
        cbar = plt.colorbar(sm, cax=cbar_ax)
        cbar.set_label('概率值', rotation=270, labelpad=15, fontsize=12)
        cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        cbar.set_ticklabels(['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'])
    
    # 使用subplots_adjust替代tight_layout来避免警告
    plt.subplots_adjust(left=0.05, right=0.85, top=0.95, bottom=0.05, wspace=0.3, hspace=0.3)
    plt.savefig('./pic/graph_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
  
def plot_comparison(results: Dict[str, Any]):
    methods = {
        'correlation': '基础相关性',
        'correlation_advanced': '高级相关性',
        'rl': '强化学习',
        'soft_xor': 'Soft-XOR',
        'stable_soft_xor': '稳定Soft-XOR'
    }
    
    # 准备数据
    method_names = []
    errors = []
    sampling_distances = []
    exact_match_ratios = []
    
    for method_key, method_name in methods.items():
        if method_key in results['errors']:
            method_names.append(method_name)
            errors.append(results['errors'][method_key])
            sampling_distances.append(results['sampling_distances'][method_key])
            exact_match_ratios.append(results['exact_match_ratios'][method_key])
    
    # 创建子图
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(30, 8))
    
    # 子图1：传统误差比较
    colors = ['lightcoral', 'salmon', 'red', 'darkred', 'maroon']
    bars1 = ax1.bar(method_names, errors, color=colors[:len(method_names)])
    
    ax1.set_title('传统误差比较（平均绝对误差）', fontsize=16, fontweight='bold', pad=20)
    ax1.set_xlabel('推断方法', fontsize=14, fontweight='bold')
    ax1.set_ylabel('平均绝对误差', fontsize=14, fontweight='bold')
    ax1.tick_params(axis='x', rotation=45, labelsize=12)
    ax1.tick_params(axis='y', labelsize=12)
    
    # 在柱子上添加数值标签
    for bar, error in zip(bars1, errors):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{error:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 子图2：新的采样距离指标比较
    bars2 = ax2.bar(method_names, sampling_distances, color=colors[:len(method_names)])
    
    ax2.set_title('采样距离指标比较（节点值平均距离差距）', fontsize=16, fontweight='bold', pad=20)
    ax2.set_xlabel('推断方法', fontsize=14, fontweight='bold')
    ax2.set_ylabel('采样距离', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45, labelsize=12)
    ax2.tick_params(axis='y', labelsize=12)
    
    # 在柱子上添加数值标签
    for bar, distance in zip(bars2, sampling_distances):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{distance:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 子图3：完全匹配率比较
    bars3 = ax3.bar(method_names, exact_match_ratios, color=colors[:len(method_names)])
    
    ax3.set_title('完全匹配率比较（采样结果完全相同的比例）', fontsize=16, fontweight='bold', pad=20)
    ax3.set_xlabel('推断方法', fontsize=14, fontweight='bold')
    ax3.set_ylabel('完全匹配率', fontsize=14, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45, labelsize=12)
    ax3.tick_params(axis='y', labelsize=12)
    
    # 在柱子上添加数值标签
    for bar, ratio in zip(bars3, exact_match_ratios):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                f'{ratio:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 使用subplots_adjust替代tight_layout，提供更好的控制
    plt.subplots_adjust(left=0.05, right=0.95, top=0.9, bottom=0.15, wspace=0.2)
    plt.savefig('./pic/comparison_chart.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 打印详细比较
    print("\n" + "=" * 100)
    print("详细性能比较")
    print("=" * 100)
    print(f"{'方法':<20s} {'传统误差':<12s} {'采样距离':<12s} {'完全匹配率':<12s} {'综合评分':<12s}")
    print("-" * 100)
    
    for i, method_name in enumerate(method_names):
        traditional_error = errors[i]
        sampling_distance = sampling_distances[i]
        exact_match_ratio = exact_match_ratios[i]
        # 综合评分：三个指标的加权平均（可以根据需要调整权重）
        composite_score = 0.4 * traditional_error + 0.3 * sampling_distance + 0.3 * (1 - exact_match_ratio)
        print(f"{method_name:<20s} {traditional_error:<12.4f} {sampling_distance:<12.4f} {exact_match_ratio:<12.4f} {composite_score:<12.4f}")
    
    print("\n说明：")
    print("- 传统误差：边概率的平均绝对误差")
    print("- 采样距离：基于采样的节点值平均距离差距")
    print("- 完全匹配率：采样结果完全相同的比例（越高越好）")
    print("- 综合评分：三个指标的加权平均（越低越好）")