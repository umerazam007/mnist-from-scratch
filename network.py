import numpy as np


class Dense:
    """Fully connected layer: Z = XW + b."""

    def __init__(self, input_dim, output_dim):
        self.W = np.random.randn(input_dim, output_dim) * np.sqrt(2.0 / input_dim)
        self.b = np.zeros((1, output_dim))
        self.dW = None
        self.db = None
        self._X = None

    def forward(self, X):
        self._X = X
        return X @ self.W + self.b

    def backward(self, dZ):
        self.dW = self._X.T @ dZ
        self.db = np.sum(dZ, axis=0, keepdims=True)
        return dZ @ self.W.T

    def params(self):
        return [(self.W, self.dW), (self.b, self.db)]


class ReLU:
    """ReLU activation: max(0, z)."""

    def __init__(self):
        self._mask = None

    def forward(self, Z):
        self._mask = Z > 0
        return Z * self._mask

    def backward(self, dA):
        return dA * self._mask

    def params(self):
        return []


class SoftmaxCrossEntropy:
    """Combined softmax + cross-entropy for numerical stability.

    The gradient simplifies to (softmax(z) - y) / m.
    See README for the full derivation.
    """

    def __init__(self):
        self._probs = None
        self._y = None

    def forward(self, Z):
        shifted = Z - np.max(Z, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        self._probs = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self._probs

    def loss(self, y_onehot):
        self._y = y_onehot
        m = y_onehot.shape[0]
        log_probs = np.log(np.clip(self._probs, 1e-12, 1.0))
        return -np.sum(y_onehot * log_probs) / m

    def backward(self):
        m = self._y.shape[0]
        return (self._probs - self._y) / m

    def params(self):
        return []


class MLP:
    """Multi-layer perceptron with manually implemented backpropagation."""

    def __init__(self, layer_dims):
        self.layers = []
        self.output = SoftmaxCrossEntropy()
        for i in range(len(layer_dims) - 1):
            self.layers.append(Dense(layer_dims[i], layer_dims[i + 1]))
            if i < len(layer_dims) - 2:
                self.layers.append(ReLU())

    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return self.output.forward(X)

    def compute_loss(self, y_onehot):
        return self.output.loss(y_onehot)

    def backward(self):
        grad = self.output.backward()
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, lr):
        for layer in self.layers:
            for param, grad in layer.params():
                param -= lr * grad

    def predict(self, X):
        return np.argmax(self.forward(X), axis=1)
