import random
from engine import Value

class Module:
    """
    一个非常迷你的“基类模块”（类似 PyTorch 的 nn.Module）

    设计目的：
    - 统一管理 parameters()（返回所有需要更新的参数）
    - 提供 zero_grad() 把所有参数的梯度清零
    """

    def zero_grad(self):
        """
        将当前模块所有参数的 grad 清零。
        训练每个 step 之前都要调用，否则梯度会在多轮中累积。
        """
        for p in self.parameters():
            p.grad = 0

    def parameters(self):
        """
        基类默认没有参数，子类（Neuron/Layer/MLP）会重写这个方法。
        """
        return []


class Neuron(Module):
    """
    “神经元”层级的模块：
    - 输入维度：nin
    - 有 nin 个权重 w，再加一个偏置 b
    - nonlin=True 时，末尾加一个 ReLU 非线性；否则是线性单元
    """

    def __init__(self, nin, nonlin=True):
        # 权重初始化为 [-1, 1] 的随机值，每个都是一个可求导的 Value
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        # 偏置项，也是一个可求导的 Value
        self.b = Value(0)
        # 是否使用非线性激活（ReLU）
        self.nonlin = nonlin

    def __call__(self, x):
        """
        前向计算：
        - x 是一个长度为 nin 的向量（list[Value]）
        - 计算加权和：sum(w_i * x_i) + b
        - 如果 nonlin=True，则通过 ReLU；否则直接返回线性结果
        """
        # 注意：这里用生成器表达式 + sum，初始值是 self.b
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        # 非线性或线性
        return act.relu() if self.nonlin else act

    def parameters(self):
        """
        返回这个神经元里所有需要更新的参数：w + b
        """
        return self.w + [self.b]

    def __repr__(self):
        """
        打印时的可读表示，方便 debug：
        - ReLUNeuron(n) 或 LinearNeuron(n)
        """
        return f"{'ReLU' if self.nonlin else 'Linear'}Neuron({len(self.w)})"


class Layer(Module):
    """
    “一层”网络：由若干个 Neuron 组成。
    - nin : 输入维度
    - nout: 这一层有多少个神经元（输出维度）
    """

    def __init__(self, nin, nout, **kwargs):
        # 这一层里有 nout 个 Neuron，每个 Neuron 都接受 nin 维输入
        self.neurons = [Neuron(nin, **kwargs) for _ in range(nout)]

    def __call__(self, x):
        """
        前向计算：
        - 对每个神经元，都喂入同一个输入向量 x
        - 收集所有输出，形成一个输出向量 out
        - 如果只有一个神经元，就直接返回这个标量（而不是长度为 1 的 list）
        """
        out = [n(x) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        """
        收集这一层所有神经元的参数，摊平成一个 list。
        """
        return [p for neuron in self.neurons for p in neuron.parameters()]

    def __repr__(self):
        """
        打印这一层时，展示里面每个神经元的信息。
        """
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"


class MLP(Module):
    """
    MLP = Multi-Layer Perceptron，多层感知机。

    用法示例：
        mlp = MLP(3, [4, 4, 1])
    表示：
        输入维度为 3
        隐藏层 / 输出层的维度依次为 4, 4, 1
        即网络结构：3 -> 4 -> 4 -> 1
    """

    def __init__(self, nin, nouts):
        """
        nin   : 输入维度
        nouts : 一个 list，表示每一层的输出维度，例如 [16, 16, 1]
        """
        # sz = [nin, 16, 16, 1] 这样的结构，方便后面 zip 成 (nin->16), (16->16), (16->1)
        sz = [nin] + nouts
        # 对于除了最后一层之外的层，nonlin=True；最后一层默认 nonlin=False（线性输出）
        self.layers = [
            Layer(sz[i], sz[i + 1], nonlin=i != len(nouts) - 1)
            for i in range(len(nouts))
        ]

    def __call__(self, x):
        """
        前向传播：
        - 依次把输入 x 传过每一层
        - 每一层的输出作为下一层的输入
        """
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        """
        收集整个网络的所有参数（每一层里的所有神经元参数）。
        用 list 嵌套展开的写法把它们平铺在一个 list 里。
        """
        return [p for layer in self.layers for p in layer.parameters()]

    def __repr__(self):
        """
        打印 MLP 的结构，把每一层的 repr 串起来。
        """
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
