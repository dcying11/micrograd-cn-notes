# micrograd-cn-notes

一个从零学习并实现 Andrej Karpathy **micrograd** 的中文笔记与教学项目。  
目标不是“重新造一个深度学习框架”，而是 **彻底弄懂计算图、反向传播，以及一个最小神经网络是如何在代码层面工作**。

本项目包含：

- 对 `engine.py`（自动求导引擎）的中文注释与解析  
- 对 `nn.py`（迷你神经网络库）的中文注释与解析  
- 我自己的学习笔记  

希望这份项目能帮助中文学习者更轻松地理解 backpropagation 的底层逻辑。

---

## 🌱 项目内容概览

### 1. 自动求导引擎（`engine.py`）

- 实现了 micrograd 的核心：`Value` 节点  
- 支持加减乘除、幂、ReLU 等基本操作  
- 自动构建 **计算图**  
- 用拓扑排序实现完整反向传播  
- 模仿 PyTorch autograd 的最小化原理

### 2. 迷你神经网络库（`nn.py`）

- `Module`：可训练模块基类（管理参数 & 清零梯度）  
- `Neuron`：带 ReLU 的最小神经元  
- `Layer`：由多个 Neuron 组成的一层  
- `MLP`：多层感知机（支持任意层数与结构）

### 3. 中文学习笔记（`notebooks/`）

包含我在学习过程中的思考、推导、实现细节等。

---

## 🧠 为什么要做这个项目？

- 想真正理解 backprop 底层机制，而不是只会调用框架  
- micrograd 的代码极小、逻辑极清晰，是学习自动求导的最佳入口  
- 亲手实现 Value + autodiff + MLP，让后续使用 PyTorch/JAX 时不再把它们当魔法  
- 网上缺少结构化、中文友好的 micrograd 学习资料，所以自己整理一份

---

## 📁 项目结构

```text
micrograd-cn-notes/
├── micrograd/
│   ├── engine.py       # 自动求导引擎（含中文注释）
│   ├── nn.py           # 迷你神经网络模块（含中文注释）
│   └── __init__.py
├── notebooks/
│   └── micrograd_notes_cn.md  # 中文学习笔记
└── README.md
