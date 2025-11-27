# micrograd 学习笔记

本笔记整理自我学习 Andrej Karpathy 的 micrograd 项目，以及自己对 backprop / computation graph / autograd engine / tiny neural network 的理解。
目的是：**搞清楚反向传播到底如何在代码层面实现，以及一个最小可用的神经网络是怎么搭起来的。**

## 前置知识（Prerequisites）

学习 micrograd 之前，需要知道一些基础：

- **Backpropagation（反向传播）**：推荐看 Stanford CS231N Lecture 4。
- **Python OOP**：因为 micrograd 的核心是一个自定义的 `Value` 类。
- **微积分 / 链式法则（Chain Rule）**：反向传播就是不断地应用链式法则。
- **拓扑排序（Topological Sort）**：因为计算图是一个有向无环图（DAG），反向传播需要按“依赖顺序”反过来走。

## 什么是 Backprop？为什么需要 Computation Graph？

Backprop 的目标：给定一个最终输出（通常是 loss），计算它对所有中间变量的导数（梯度）。

但如果只有公式，计算过程很难手写。微分需要按链式法则层层展开，所以我们需要一个更结构化的方法。

这就是 **Computation Graph（计算图）**：

- 每个节点存一个数值
- 每条边表示一次运算
- Forward pass：算数值
- Backward pass：从输出向前回推梯度
- 每个节点的梯度 = **上游梯度（upstream gradient） × 本地梯度（local gradient）**
  - Add：gradient distributor（把梯度原封不动地分发给两个输入）
  - Mul：gradient switcher（梯度乘以另一个输入）
  - Max：gradient router（梯度只往取最大值的分支走）

计算图是 **有向无环图（DAG）**，所以在反向传播时需要做一个 **拓扑排序**，确保children节点先算，再回传给parent节点。

## 手写自动求导引擎 engine.py 

`engine.py` 是 micrograd 的核心，它实现了一个极简版的 autograd 引擎。这个文件的本质，是模仿 PyTorch 的 `Tensor` + autograd 系统，让我们不用手算梯度。

### 核心类：`Value`

一个 `Value` 就是计算图里的一个节点，里面存：

- `data`：当前值（标量）
- `grad`：梯度
- `_prev`：它是由哪些节点算出来的
- `_op`：是通过什么运算产生的，用于 debug
- `_backward()`：本节点如何把梯度传给前驱节点

### 反向传播 `backward()`

`backward()` 做两件事：

1. **拓扑排序（topo sort）**：把计算图按依赖顺序排成一个列表
2. **反向传递**：
   - 把最终节点的梯度设为 1
   - 按逆序依次执行每个节点的 `_backward()`

这就是完整链式法则。

### 为什么是 `+=` 而不是 `=`？

如果同一个 Value 在计算中被用多次，它的 gradient 应该累加，这叫 **gradient accumulation**。
 例如：`c = a + a`，最终 `dc/da = 2`，所以梯度需要叠加。以 Add 为例，也就是 `self.grad += 1 * out.grad` 而不是`self.grad = 1 * out.grad`

## nn.py 的作用

`nn.py` 是在自动求导引擎之上封装的一层“神经网络构建工具”，模仿 PyTorch 的：

- `nn.Module`
- `nn.Linear`
- `nn.Sequential` / `nn.MLP`

让我们不用自己手动管理参数、手写 forward、收集 weights。

### 1. `Module`

所有可训练模块的基类。提供两个关键方法：

- `parameters()`：返回模块中所有需要更新的参数
- `zero_grad()`：在每次训练 step 前把梯度归零（否则会累积）

### 2. `Neuron`

一个最小神经元：

- 包含 `w`（权重列表）和 `b`（偏置）
- 前向为：`sum(w_i * x_i) + b`
- 可以加 ReLU 非线性

### 3. `Layer`

一层神经网络 = 多个 Neuron。
 前向（forward）就是对每个 neuron 各算一次。

### 4. `MLP`

多层感知机（Multi-Layer Perceptron）：

例如：MLP(3, [4,4,1])

代表结构：3 -> 4 -> 4 -> 1

每一层都是一个 Layer，对上一层的输出继续前向传播。

结合 engine.py 和 nn.py 我们就可以实现一个最简单的神经网络模型。

## 实现中的一些细节

### 1. 原子操作 vs 高级操作

实现 Value 时，有两个选择：

- atomic level：`+ - * / **`
- wrapped ops：`tanh`, `sigmoid`, `ReLU`

只要能写出 forward 和 backward，两种都行。

### 2. 一个常见错误：忘记 zero_grad

如果不在每轮训练前 `zero_grad()`，梯度会累积，导致训练错乱。

### 3. neuron → layer → MLP 的结构

这是一个清晰的分层设计：

- 最底层：`Value`
- 再往上：`Neuron`
- 再往上：`Layer`
- 最上：`MLP`

跟 PyTorch 的设计如出一辙，只是更小更透明。

## 总结

micrograd 用不到百行的代码展示了：

- 如何构建计算图
- 如何用拓扑排序执行反向传播
- 如何实现局部梯度（local gradient）
- 如何封装一个 mini neural network 库
- 如何训练一个小模型

学习 micrograd 的意义不在于“写一个高性能深度学习框架”，而在于**把自动求导与神经网络真正看懂**，不再把 backprop 当黑盒。