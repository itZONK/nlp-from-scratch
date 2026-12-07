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

def train(
    X: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    bias: float,
    learning_rate: float,
    epochs: int
) -> tuple[np.ndarray, float, list[float]]:

    #获取epochs，表示训练轮数
    #在每个epochs中先记录loss_history,先初始化这个list
    loss_history = []
    #记录第一次的初始loss
    error_f = ((X@weights + bias) - y_true)
    loss_f = np.mean(error_f ** 2)
    #添加这个loss到记录里面
    loss_history.append(loss_f)

    #开始循环训练
    for i in range(epochs):
        # 更新权重和偏置
        weights, bias = gradient_step(X, y_true, weights, bias, learning_rate)
        #计算每一步的loss
        error =  ((X@weights + bias) - y_true)
        loss = np.mean(error ** 2)
        # 添加到history
        loss_history.append(loss)

    return weights, bias, loss_history



def main():
    X = np.array([
        [1, 0, 2],
        [1, 1, 0],
        [0, 2, 1],
        [3, 0, 0]
    ])

    y_true = np.array([5.0, 3.0, 1.0, 8.0])

    weights = np.zeros(3)
    bias = 0.0
    learning_rate = 0.1
    epochs = 100

    new_w, new_b, loss_history = train(
        X,
        y_true,
        weights,
        bias,
        learning_rate,
        epochs
    )

    # Test 1: 返回值结构
    assert new_w.shape == (3,)
    assert np.ndim(new_b) == 0
    assert isinstance(loss_history, list)
    assert len(loss_history) == epochs + 1

    print("Test 1: Output shape passed!")

    # Test 2: 初始 Loss 和第一次更新
    assert np.isclose(loss_history[0], 24.75)
    assert np.isclose(loss_history[1], 2.13125)

    print("Test 2: Initial and first loss passed!")

    # Test 3: 验证训练效果
    assert loss_history[-1] < 0.001

    print("Test 3: Training passed!")

    # Test 4: 验证每轮 Loss 是否下降
    assert all(
        loss_history[i + 1] <= loss_history[i]
        for i in range(epochs)
    )

    print("Test 4: Loss reduction passed!")

    # Test 5: 原始参数没有被修改
    assert np.allclose(weights, [0, 0, 0])
    assert np.isclose(bias, 0.0)

    print("Test 5: Original parameters passed!")

    # Test 6: 最终参数与 Loss 记录一致
    y_pred = X @ new_w + new_b
    final_loss = ((y_pred - y_true) ** 2).mean()

    assert np.isclose(final_loss, loss_history[-1])

    print("Test 6: Final loss passed!")

    print()
    print("Trained weights:", new_w)
    print("Trained bias:", new_b)
    print("Predictions:", y_pred)
    print("True labels:", y_true)

    print()
    for epoch in [0, 1, 10, 50, 100]:
        print(f"Epoch {epoch}: Loss = {loss_history[epoch]:.8f}")

    print()
    print("All tests passed!")


if __name__ == "__main__":
    main()