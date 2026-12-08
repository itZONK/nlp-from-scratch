import numpy as np
from src.textlab.day11.gradient import compute_gradients


def compute_loss(X, y_true, weights, bias):
    error = X @ weights + bias - y_true
    return np.mean(error ** 2)


def numerical_gradients(
    X: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    bias: float,
    epsilon: float
) -> tuple[np.ndarray, float]:
    #使用中心差分计算梯度的近似值

    #1.计算偏置的梯度
    gradient_bias = (compute_loss(X,y_true,weights,bias+epsilon) - compute_loss(X,y_true,weights,bias-epsilon)) / (2*epsilon)

    #2.计算权重的梯度
    gradient_weights = []
    #2.1计算权重的梯度的时候每一个权重w都当做一个变量来各自求”偏导“
    for i in range(weights.size):
        weights_minus = weights.copy()
        weights_plus = weights.copy()
        weights_plus[i] = weights_plus[i] + epsilon
        weights_minus[i] = weights_minus[i] - epsilon

        gradient_wi = (compute_loss(X,y_true,weights_plus,bias) - compute_loss(X,y_true,weights_minus,bias))/(2*epsilon)
        gradient_weights.append(gradient_wi)

    return gradient_weights,gradient_bias





def main():
    X = np.array([
        [1, 0, 2],
        [1, 1, 0],
        [0, 2, 1],
        [3, 0, 0]
    ])

    y_true = np.array([5.0, 3.0, 1.0, 8.0])

    weights = np.array([2.0, -0.5, 1.0])
    bias = 0.5

    epsilon = 1e-5

    # 第一种方法：数学公式计算的梯度
    analytical_w, analytical_b = compute_gradients(
        X, y_true, weights, bias
    )

    # 第二种方法：数值差分计算的梯度
    numerical_w, numerical_b = numerical_gradients(
        X, y_true, weights, bias, epsilon
    )

    print("Analytical gradient:")
    print("weights:", analytical_w)
    print("bias:", analytical_b)

    print()

    print("Numerical gradient:")
    print("weights:", numerical_w)
    print("bias:", numerical_b)

    print()

    # 比较两种方法
    assert np.allclose(
        analytical_w,
        numerical_w,
        atol=1e-6,
        rtol=1e-5
    )

    assert np.isclose(
        analytical_b,
        numerical_b,
        atol=1e-6,
        rtol=1e-5
    )

    # 验证原始参数没有被修改
    assert np.allclose(weights, [2.0, -0.5, 1.0])
    assert np.isclose(bias, 0.5)

    print("Max weight gradient difference:",
          np.max(np.abs(analytical_w - numerical_w)))

    print("Bias gradient difference:",
          abs(analytical_b - numerical_b))

    print()
    print("Gradient checking passed!")


if __name__ == "__main__":
    main()