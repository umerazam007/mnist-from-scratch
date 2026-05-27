# Neural Network from Scratch

A multi-layer perceptron trained on MNIST, implemented entirely in NumPy. No autograd, no PyTorch, no TensorFlow — every gradient is derived by hand and coded explicitly.

**Architecture:** 784 → 128 (ReLU) → 64 (ReLU) → 10 (Softmax) — **97%+ test accuracy**

## Why This Exists

My [GNN citation network project](../graph-ml-citation-network) uses PyTorch Geometric. This project proves I understand what happens underneath: forward passes, backpropagation via the chain rule, and gradient descent — all written from the ground up.

## Gradient Derivations

### Notation

| Symbol | Meaning |
|--------|---------|
| $X$ | Input matrix, shape $(m, n_{in})$ — $m$ samples, $n_{in}$ features |
| $W^{[l]}, b^{[l]}$ | Weights and biases of layer $l$ |
| $Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$ | Pre-activation at layer $l$ |
| $A^{[l]} = \sigma(Z^{[l]})$ | Post-activation at layer $l$, where $A^{[0]} = X$ |
| $P = \text{softmax}(Z^{[L]})$ | Output probabilities |
| $Y$ | One-hot labels, shape $(m, C)$ |

### Loss: Cross-Entropy

$$\mathcal{L} = -\frac{1}{m} \sum_{i=1}^{m} \sum_{j=1}^{C} Y_{ij} \ln P_{ij}$$

### Softmax + Cross-Entropy Gradient (Combined)

The softmax function for sample $i$, class $j$:

$$P_{ij} = \frac{e^{Z_{ij}}}{\sum_{k=1}^{C} e^{Z_{ik}}}$$

Taking $\partial \mathcal{L} / \partial Z^{[L]}$ and working through the calculus (the key identity is $\partial P_j / \partial Z_k = P_j(\delta_{jk} - P_k)$, where $\delta_{jk}$ is the Kronecker delta):

$$\frac{\partial \mathcal{L}}{\partial Z^{[L]}} = \frac{1}{m}(P - Y)$$

This is why softmax and cross-entropy are combined in practice — the gradient collapses to a clean subtraction. Numerically stable, easy to implement, easy to verify.

### Dense Layer Backward Pass

Given $\frac{\partial \mathcal{L}}{\partial Z^{[l]}}$ flowing back from the layer above:

$$\frac{\partial \mathcal{L}}{\partial W^{[l]}} = (A^{[l-1]})^T \cdot \frac{\partial \mathcal{L}}{\partial Z^{[l]}}$$

$$\frac{\partial \mathcal{L}}{\partial b^{[l]}} = \sum_{\text{rows}} \frac{\partial \mathcal{L}}{\partial Z^{[l]}}$$

$$\frac{\partial \mathcal{L}}{\partial A^{[l-1]}} = \frac{\partial \mathcal{L}}{\partial Z^{[l]}} \cdot (W^{[l]})^T$$

Each line is a direct application of the chain rule through $Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}$.

### ReLU Backward Pass

$$\frac{\partial \mathcal{L}}{\partial Z^{[l]}} = \frac{\partial \mathcal{L}}{\partial A^{[l]}} \odot \mathbb{1}(Z^{[l]} > 0)$$

Element-wise multiply by a binary mask. The gradient passes through where the neuron was active and is killed where it was zero.

### Full Chain

Putting it together for our 3-layer network, the backward pass is:

1. $dZ^{[3]} = \frac{1}{m}(P - Y)$
2. $dW^{[3]} = (A^{[2]})^T \cdot dZ^{[3]}, \quad db^{[3]} = \text{colsum}(dZ^{[3]})$
3. $dA^{[2]} = dZ^{[3]} \cdot (W^{[3]})^T$
4. $dZ^{[2]} = dA^{[2]} \odot \mathbb{1}(Z^{[2]} > 0)$
5. $dW^{[2]} = (A^{[1]})^T \cdot dZ^{[2]}, \quad db^{[2]} = \text{colsum}(dZ^{[2]})$
6. $dA^{[1]} = dZ^{[2]} \cdot (W^{[2]})^T$
7. $dZ^{[1]} = dA^{[1]} \odot \mathbb{1}(Z^{[1]} > 0)$
8. $dW^{[1]} = X^T \cdot dZ^{[1]}, \quad db^{[1]} = \text{colsum}(dZ^{[1]})$

### SGD Update

$$W^{[l]} \leftarrow W^{[l]} - \alpha \cdot \frac{\partial \mathcal{L}}{\partial W^{[l]}}$$

$$b^{[l]} \leftarrow b^{[l]} - \alpha \cdot \frac{\partial \mathcal{L}}{\partial b^{[l]}}$$

With learning rate decay: $\alpha_{t+1} = \alpha_t \cdot \gamma$ after each epoch ($\gamma = 0.95$).

## Gradient Checking

Before training, `gradient_check.py` verifies every analytical gradient against a numerical estimate using two-sided finite differences:

$$\frac{\partial \mathcal{L}}{\partial \theta_i} \approx \frac{\mathcal{L}(\theta_i + \varepsilon) - \mathcal{L}(\theta_i - \varepsilon)}{2\varepsilon}$$

If the relative error between the analytical and numerical gradient exceeds $10^{-5}$ for any parameter, the check fails.

## Results

### Training Curves

![Training curves](results/training_curves.png)

### Confusion Matrix

![Confusion matrix](results/confusion_matrix.png)

### Sample Predictions

![Sample predictions](results/sample_predictions.png)

## Project Structure

```
├── network.py          # Dense, ReLU, SoftmaxCrossEntropy, MLP
├── gradient_check.py   # Numerical gradient verification
├── train.py            # Training loop, evaluation, plotting
├── requirements.txt
└── results/            # Generated training curves and plots
```

## Usage

```bash
pip install -r requirements.txt

# Verify gradients are correct before training
python gradient_check.py

# Train and evaluate
python train.py
```

## Implementation Details

- **Weight init:** He initialization ($W \sim \mathcal{N}(0, \sqrt{2/n_{in}})$) — matched to ReLU's variance-preserving property
- **Numerical stability:** Softmax uses the max-shift trick ($e^{z_i - \max(z)}$) to prevent overflow
- **No frameworks:** NumPy is the only computational dependency. scikit-learn loads the dataset; matplotlib plots results.
