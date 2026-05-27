"""Numerical gradient checking to verify backpropagation correctness.

For each parameter theta_i, we estimate:
    dL/d(theta_i) ~ [L(theta_i + eps) - L(theta_i - eps)] / (2 * eps)
and compare against the analytical gradient from backprop.
"""

import numpy as np
from network import MLP


def numerical_gradient(network, X, y_onehot, epsilon=1e-5):
    grads = []
    for layer in network.layers:
        for param, _ in layer.params():
            grad = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"])
            while not it.finished:
                idx = it.multi_index
                original = param[idx]

                param[idx] = original + epsilon
                network.forward(X)
                loss_plus = network.compute_loss(y_onehot)

                param[idx] = original - epsilon
                network.forward(X)
                loss_minus = network.compute_loss(y_onehot)

                grad[idx] = (loss_plus - loss_minus) / (2 * epsilon)
                param[idx] = original
                it.iternext()
            grads.append(grad)
    return grads


def check_gradients(layer_dims=(5, 4, 3), n_samples=10, epsilon=1e-5, threshold=1e-5):
    np.random.seed(42)

    network = MLP(list(layer_dims))
    X = np.random.randn(n_samples, layer_dims[0])
    y = np.random.randint(0, layer_dims[-1], n_samples)
    y_onehot = np.zeros((n_samples, layer_dims[-1]))
    y_onehot[np.arange(n_samples), y] = 1.0

    network.forward(X)
    network.compute_loss(y_onehot)
    network.backward()

    analytical = []
    for layer in network.layers:
        for _, grad in layer.params():
            analytical.append(grad.copy())

    numerical = numerical_gradient(network, X, y_onehot, epsilon)

    print("Gradient Check")
    print("=" * 65)

    all_passed = True
    for i, (a, n) in enumerate(zip(analytical, numerical)):
        norm_sum = np.abs(a) + np.abs(n)
        rel_error = np.max(np.abs(a - n) / np.maximum(norm_sum, 1e-8))
        max_diff = np.max(np.abs(a - n))
        passed = rel_error < threshold
        all_passed = all_passed and passed

        status = "PASS" if passed else "FAIL"
        print(
            f"  Param {i:2d}  |  shape {str(a.shape):>10s}  |  "
            f"max_diff: {max_diff:.2e}  rel_err: {rel_error:.2e}  [{status}]"
        )

    print("=" * 65)
    if all_passed:
        print("All gradients match. Backpropagation is correct.")
    else:
        print("GRADIENT MISMATCH. Review the backward pass.")

    return all_passed


if __name__ == "__main__":
    print("Running gradient check on small network (5 -> 4 -> 3)...\n")
    check_gradients(layer_dims=(5, 4, 3))
    print()
    print("Running gradient check on deeper network (5 -> 4 -> 4 -> 3)...\n")
    check_gradients(layer_dims=(5, 4, 4, 3))
