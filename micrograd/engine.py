class Value:
    """ stores a single scalar value and its gradient 
    Value 类 = 计算图里的一个「节点/node」
    每个节点上存：
    - data：当前这个标量的数值
    - grad：反向传播时，这个标量对最终 loss 的导数 dL/d(data)
    """

    def __init__(self, data, _children=(), _op=''):
        # 标量数值本身
        self.data = data
        # 这个节点的梯度（反向传播的结果），初始化为 0
        self.grad = 0

        # 下面这几个是为了 “构建计算图（computation graph）” 用的内部变量
        # _backward：保存“如何从当前节点把梯度传回上一层”
        self._backward = lambda: None
        # _prev：当前节点的children节点集合（这个节点是由哪些节点算出来的）
        self._prev = set(_children)
        # _op：记录产生这个节点的运算类型（+、*、** 等），主要方便可视化 / debug
        self._op = _op

    def __add__(self, other):
        # 支持 Value + 标量：如果 other 不是 Value，就自动包一层 Value
        other = other if isinstance(other, Value) else Value(other)
        # forward：数值相加，并把 self、other 作为children连进计算图
        out = Value(self.data + other.data, (self, other), '+')

        # backward：定义 out 对 self、other 的梯度如何反传
        def _backward():
            # d(out)/d(self) = 1，所以链式法则：self.grad += 1 * out.grad，所以我们说Add: gradient distributor
            self.grad += out.grad
            # d(out)/d(other) = 1，同理
            other.grad += out.grad
        out._backward = _backward

        return out

    def __mul__(self, other):
        # 同样支持 Value * 标量
        other = other if isinstance(other, Value) else Value(other)
        # forward：普通乘法
        out = Value(self.data * other.data, (self, other), '*')

        # backward：乘法的局部梯度
        def _backward():
            # out = self * other
            # d(out)/d(self) = other.data，所以我们说Mul: gradient switcher
            self.grad += other.data * out.grad
            # d(out)/d(other) = self.data，所以我们说Mul: gradient switcher
            other.grad += self.data * out.grad
        out._backward = _backward

        return out

    def __pow__(self, other):
        # 目前只支持幂指数是 int 或 float
        assert isinstance(other, (int, float)), "only supporting int/float powers for now"
        # forward：self ** other
        out = Value(self.data**other, (self,), f'**{other}')

        # backward：幂函数的导数
        # d(x^n)/dx = n * x^(n-1)
        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        out._backward = _backward

        return out

    def relu(self):
        # ReLU：小于 0 的部分置 0，大于等于 0 保持原值
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')

        def _backward():
            # ReLU 的导数：x > 0 时为 1，否则为 0
            # 这里 (out.data > 0) 是布尔值，会自动转成 0/1
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward

        return out

    def backward(self):
        """
        从当前节点开始，执行一次完整的反向传播：
        1. 先把整张计算图做一个拓扑排序（topological sort）
        2. 再从输出往回，按照拓扑序反过来依次调用每个节点的 _backward()
        """

        # 1. 拓扑排序：把当前图里所有会影响到 self 的节点按依赖顺序排好
        topo = []
        visited = set()

        def build_topo(v):
            # DFS 深度优先遍历：先把所有前驱节点处理完，再把自己放进 topo
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 2. 反向传播：从输出节点开始往前，依次调用每个节点自己的 _backward()
        # 对“最终输出”本身，d(self)/d(self) = 1，所以把 self.grad 设为 1 作为起点
        self.grad = 1
        for v in reversed(topo):
            v._backward()

    # 下面这些是“运算符重载”，为了写起来更像数学公式：

    def __neg__(self):  # -self
        return self * -1

    def __radd__(self, other):  # other + self
        return self + other

    def __sub__(self, other):  # self - other
        return self + (-other)

    def __rsub__(self, other):  # other - self
        return other + (-self)

    def __rmul__(self, other):  # other * self
        return self * other

    def __truediv__(self, other):  # self / other
        # 除法：self * other**-1
        return self * other**-1

    def __rtruediv__(self, other):  # other / self
        # other * self**-1
        return other * self**-1

    def __repr__(self):
        # 打印这个对象的时候，方便看到当前 data 和 grad
        return f"Value(data={self.data}, grad={self.grad})"
