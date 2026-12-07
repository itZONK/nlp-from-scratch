import numpy as np

def compute_gradients(
    X: np.ndarray,
    y_true: np.ndarray,
    weights: np.ndarray,
    bias: float
) -> tuple[np.ndarray, float]:
    #先计算weight的梯度
    #然后计算bias的梯度
    error = y_true - (X@weights+bias)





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

    grad_weights, grad_bias = compute_gradients(
        X, y_true, weights, bias
    )

    assert np.allclose(
        grad_weights,
        np.array([-3.0, -1.0, -0.75])
    )

    assert np.isclose(grad_bias, -1.75)

    assert grad_weights.shape == weights.shape
    assert np.ndim(grad_bias) == 0

    print("Gradient weights:", grad_weights)
    print("Gradient bias:", grad_bias)
    print("All tests passed!")


if __name__ == "__main__":
    main()