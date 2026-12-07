import numpy as np


def compute_gradients(
    X: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    bias: float
) -> tuple[np.ndarray, float]:
    assert X.shape[-1] == weights.shape[0]
    y_pred = X @ weights + bias  #表达预测值

    error = y_pred - y_true   #表达预测值和真实值的误差

    n = error.size  #样本数量

    #计算偏置b的梯度
    #mse = 1/n∑（ei²）
    #对b求导得到grad_b = 2/n∑（ei）
    grad_b = 2/n * np.sum(error)


    # 计算权重w的梯度
    #其实就是求（y-p - y-t）对w求导
    #也就是y-p对w求导
    #导出来是每个w（w【0】，w【1】。。。。）都是一个求和的值
    #这个值是X的列（也就是yi，每个样本对应位置）求和
    grad_w = (2 / error.size) * (X.T @ error)

    return grad_w, grad_b


def gradient_step(
        X: np.ndarray,
        y_true: np.ndarray,
        weights: np.ndarray,
        bias: float,
        learning_rate: float
    ) -> tuple[np.ndarray, float]:
    #更新w和b的值，更新的规则是
    gradient_w,gradient_b = compute_gradients(X,y_true,weights,bias)
    new_w = weights - learning_rate * gradient_w
    new_b = bias - learning_rate * gradient_b

    return new_w,new_b



def main():
    # Test 1: 梯度计算
    X = np.array([
        [1, 0, 2],
        [1, 1, 0],
        [0, 2, 1],
        [3, 0, 0]
    ])

    y_true = np.array([5.0, 3.0, 1.0, 8.0])
    weights = np.array([2.0, -0.5, 1.0])
    bias = 0.5

    grad_w, grad_b = compute_gradients(
        X, y_true, weights, bias
    )

    assert grad_w.shape == weights.shape
    assert np.ndim(grad_b) == 0
    assert np.allclose(grad_w, [-3.0, -1.0, -0.75])
    assert np.isclose(grad_b, -1.75)

    print("Test 1: Gradient calculation passed!")

    # Test 2: 单次参数更新
    learning_rate = 0.1

    new_w, new_b = gradient_step(
        X, y_true, weights, bias, learning_rate
    )

    assert new_w.shape == weights.shape
    assert np.ndim(new_b) == 0
    assert np.allclose(new_w, [2.3, -0.4, 1.075])
    assert np.isclose(new_b, 0.675)

    # 检查原始参数是否被修改
    assert np.allclose(weights, [2.0, -0.5, 1.0])
    assert np.isclose(bias, 0.5)

    print("Test 2: Parameter update passed!")

    # Test 3: 验证 Loss 是否下降
    old_loss = ((X @ weights + bias - y_true) ** 2).mean()
    new_loss = ((X @ new_w + new_b - y_true) ** 2).mean()

    assert np.isclose(old_loss, 0.9375)
    assert np.isclose(new_loss, 0.09484375)
    assert new_loss < old_loss

    print("Test 3: Loss reduction passed!")
    print()
    print("Old weights:", weights)
    print("New weights:", new_w)
    print("Old bias:", bias)
    print("New bias:", new_b)
    print("Old loss:", old_loss)
    print("New loss:", new_loss)
    print()

    # Test 4: 不同 shape 的梯度计算
    X = np.array([
        [1, 2],
        [3, 0],
        [0, 1]
    ])

    y_true = np.array([0.0, 2.0, 1.0])
    weights = np.array([1.0, -1.0])
    bias = 0.5

    grad_w, grad_b = compute_gradients(
        X, y_true, weights, bias
    )

    assert grad_w.shape == (2,)
    assert np.ndim(grad_b) == 0
    assert np.allclose(grad_w, [8 / 3, -5 / 3])
    assert np.isclose(grad_b, -1 / 3)

    print("Test 4: Different shape passed!")
    print("All tests passed!")


if __name__ == "__main__":
    main()