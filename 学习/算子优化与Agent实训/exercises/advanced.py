"""第 8 课。先写 FP32 数学参考，再独立扩展 CUDA；不借用答案。"""


def softmax(x):
    raise NotImplementedError('先稳定地减行最大值，再计算指数和归一化')


def rmsnorm(x, gamma, eps=1e-5):
    raise NotImplementedError('平方均值沿哪一维？gamma 的形状是什么？')


def matmul(a, b):
    raise NotImplementedError('先写三层循环，再与 PyTorch 矩阵乘比较')
