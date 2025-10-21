# 图翻转概率推断框架

基于多种机器学习方法的图翻转概率推断系统，用于从观测数据中推断图中每条边的翻转概率。

## 核心功能

- **图翻转模拟器**: 根据边概率生成观测数据
- **多种推断方法**: 实现6种不同的概率推断算法
- **性能评估**: 使用传统误差、采样距离、完全匹配率等指标评估
- **可视化**: 生成图结构可视化和性能对比图表

## 推断方法

1. **基础相关性推断** - 基于顶点间相关性分析
2. **高级相关性推断** - 改进的数值稳定性版本
3. **强化学习推断** - 使用强化学习优化，包含多种探索机制
4. **Soft-XOR推断** - 基于梯度下降的交叉熵损失优化
5. **稳定Soft-XOR推断** - 结合遗传算法和梯度下降的混合策略
6. **采样匹配推断** - 基于采样匹配度的全新方法
7. **混合推断** - NLL快速收敛 + 采样匹配精调

## 文件结构

```
stim_try/
├── main.py                    # 主程序入口
├── src/
│   ├── graph_simulator.py     # 图翻转模拟器
│   └── visualization.py       # 可视化工具
├── solutions/
│   ├── correlation_inference.py           # 相关性推断
│   ├── reinforcement_learning_inference.py # 强化学习推断
│   ├── soft_xor_inference.py             # Soft-XOR推断
│   └── sampling_based_inference.py        # 采样匹配推断
└── pic/                        # 生成的图片
```

## 快速开始

```bash
python main.py
```

## 依赖

- Python 3.7+
- NumPy
- PyTorch
- NetworkX
- Matplotlib

## 输出

- 图结构可视化 (`graph_visualization.png`)
- 性能对比图表 (`comparison_chart.png`)
- 控制台输出详细的性能指标对比
