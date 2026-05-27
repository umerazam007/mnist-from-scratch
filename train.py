import numpy as np
import time
import os

from network import MLP


def load_mnist():
    from sklearn.datasets import fetch_openml

    print("Loading MNIST...")
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    X, y = mnist.data, mnist.target.astype(int)

    X = X / 255.0

    X_train, X_test = X[:60000], X[60000:]
    y_train, y_test = y[:60000], y[60000:]
    return X_train, y_train, X_test, y_test


def to_onehot(y, num_classes=10):
    oh = np.zeros((y.shape[0], num_classes))
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh


def train(
    epochs=30,
    batch_size=128,
    lr=0.1,
    lr_decay=0.95,
    layer_dims=(784, 128, 64, 10),
):
    X_train, y_train, X_test, y_test = load_mnist()
    y_train_oh = to_onehot(y_train)
    y_test_oh = to_onehot(y_test)

    np.random.seed(42)
    network = MLP(list(layer_dims))

    history = {"train_loss": [], "test_loss": [], "train_acc": [], "test_acc": []}
    n_batches = len(X_train) // batch_size

    print(f"\nArchitecture: {' -> '.join(str(d) for d in layer_dims)}")
    print(f"Hyperparams:  epochs={epochs}  batch_size={batch_size}  lr={lr}  lr_decay={lr_decay}")
    print("=" * 75)

    for epoch in range(epochs):
        t0 = time.time()

        perm = np.random.permutation(len(X_train))
        X_shuf = X_train[perm]
        y_shuf = y_train_oh[perm]

        epoch_loss = 0.0
        for i in range(n_batches):
            s = i * batch_size
            X_batch = X_shuf[s : s + batch_size]
            y_batch = y_shuf[s : s + batch_size]

            network.forward(X_batch)
            epoch_loss += network.compute_loss(y_batch)
            network.backward()
            network.update(lr)

        lr *= lr_decay

        train_loss = epoch_loss / n_batches
        network.forward(X_test)
        test_loss = network.compute_loss(y_test_oh)
        train_acc = np.mean(network.predict(X_train) == y_train)
        test_acc = np.mean(network.predict(X_test) == y_test)

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["train_acc"].append(train_acc)
        history["test_acc"].append(test_acc)

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch + 1:2d}/{epochs}  |  "
            f"loss: {train_loss:.4f} / {test_loss:.4f}  |  "
            f"acc: {train_acc:.4f} / {test_acc:.4f}  |  "
            f"{elapsed:.1f}s"
        )

    print("=" * 75)
    print(f"Final test accuracy: {history['test_acc'][-1]:.4f}")

    plot_results(history)
    plot_confusion(network, X_test, y_test)
    plot_samples(network, X_test, y_test)
    return network, history


def plot_results(history):
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    epochs = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs, history["train_loss"], label="Train")
    ax1.plot(epochs, history["test_loss"], label="Test")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train")
    ax2.plot(epochs, history["test_acc"], label="Test")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/training_curves.png", dpi=150)
    plt.close()
    print("\nSaved results/training_curves.png")


def plot_confusion(network, X_test, y_test):
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)
    preds = network.predict(X_test)

    matrix = np.zeros((10, 10), dtype=int)
    for true, pred in zip(y_test, preds):
        matrix[true, pred] += 1

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(matrix, cmap="Blues")
    for i in range(10):
        for j in range(10):
            color = "white" if matrix[i, j] > matrix.max() / 2 else "black"
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color=color, fontsize=8)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig("results/confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved results/confusion_matrix.png")


def plot_samples(network, X_test, y_test, n=25):
    import matplotlib.pyplot as plt

    os.makedirs("results", exist_ok=True)
    preds = network.predict(X_test)

    misclassified = np.where(preds != y_test)[0]
    correct = np.where(preds == y_test)[0]

    fig, axes = plt.subplots(5, 5, figsize=(8, 8))
    indices = np.concatenate([
        np.random.choice(correct, min(20, len(correct)), replace=False),
        np.random.choice(misclassified, min(5, len(misclassified)), replace=False),
    ])
    np.random.shuffle(indices)

    for ax, idx in zip(axes.flat, indices[:25]):
        ax.imshow(X_test[idx].reshape(28, 28), cmap="gray")
        color = "green" if preds[idx] == y_test[idx] else "red"
        ax.set_title(f"{preds[idx]} (true: {y_test[idx]})", fontsize=9, color=color)
        ax.axis("off")

    plt.suptitle("Sample Predictions (red = wrong)", fontsize=12)
    plt.tight_layout()
    plt.savefig("results/sample_predictions.png", dpi=150)
    plt.close()
    print("Saved results/sample_predictions.png")


if __name__ == "__main__":
    train()
