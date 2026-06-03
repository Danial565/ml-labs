import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json
import matplotlib.pyplot as plt

np.random.seed(42)



def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_derivative(x):
    s = sigmoid(x)
    return s * (1 - s)

def softmax(x):
    e = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

class Layer:
    def __init__(self, input_size, output_size, activation='sigmoid'):
        self.W = np.random.randn(input_size, output_size) * np.sqrt(2.0 / input_size)
        self.b = np.zeros((1, output_size))
        self.activation = activation
        self.input = None
        self.z = None
        self.output = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.input = x
        self.z = x @ self.W + self.b
        if self.activation == 'sigmoid':
            self.output = sigmoid(self.z)
        elif self.activation == 'softmax':
            self.output = softmax(self.z)
        else:
            self.output = self.z
        return self.output

    def backward(self, delta):
        if self.activation == 'sigmoid':
            delta = delta * sigmoid_derivative(self.z)
        self.dW = self.input.T @ delta
        self.db = delta.sum(axis=0, keepdims=True)
        return delta @ self.W.T

class NeuralNetwork:
    def __init__(self, layers_config):
        self.layers = []
        for i in range(len(layers_config) - 1):
            act = 'softmax' if i == len(layers_config) - 2 else 'sigmoid'
            self.layers.append(Layer(layers_config[i], layers_config[i+1], activation=act))

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def cross_entropy_loss(self, y_pred, y_true):
        n = y_true.shape[0]
        log_pred = np.log(np.clip(y_pred, 1e-15, 1))
        return -np.sum(y_true * log_pred) / n

    def backward(self, y_pred, y_true, lr):
        delta = (y_pred - y_true) / y_true.shape[0]
        for layer in reversed(self.layers):
            delta = layer.backward(delta)
        for layer in self.layers:
            layer.W -= lr * layer.dW
            layer.b -= lr * layer.db

    def fit(self, X, y, epochs=1000, lr=0.1, verbose=False):
        history = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = self.cross_entropy_loss(y_pred, y)
            self.backward(y_pred, y, lr)
            if epoch % 100 == 0:
                acc = accuracy_score(y.argmax(1), y_pred.argmax(1))
                history.append({'epoch': epoch, 'loss': float(loss), 'acc': float(acc)})
                if verbose:
                    print(f"Epoch {epoch}: loss={loss:.4f}, acc={acc:.4f}")
        return history

    def predict(self, X):
        return self.forward(X).argmax(axis=1)


iris = load_iris()
X_raw = iris.data
y_raw = iris.target


X_2d = X_raw[:, :2]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_2d)


def one_hot(y, n_classes):
    oh = np.zeros((len(y), n_classes))
    oh[np.arange(len(y)), y] = 1
    return oh

y_oh = one_hot(y_raw, 3)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_oh, test_size=0.3, random_state=42, stratify=y_raw)

y_train_labels = y_train.argmax(1)
y_test_labels = y_test.argmax(1)


model1 = NeuralNetwork([2, 3])
hist1 = model1.fit(X_train, y_train, epochs=2000, lr=0.5)

y_pred1_test = model1.predict(X_test)
y_pred1_train = model1.predict(X_train)


model2 = NeuralNetwork([2, 10, 10, 3])
hist2 = model2.fit(X_train, y_train, epochs=2000, lr=0.1)

y_pred2_test = model2.predict(X_test)
y_pred2_train = model2.predict(X_train)


def get_metrics(y_true, y_pred):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'confusion': confusion_matrix(y_true, y_pred).tolist()
    }

metrics1_train = get_metrics(y_train_labels, y_pred1_train)
metrics1_test  = get_metrics(y_test_labels,  y_pred1_test)
metrics2_train = get_metrics(y_train_labels, y_pred2_train)
metrics2_test  = get_metrics(y_test_labels,  y_pred2_test)


h = 0.05
x_min, x_max = X_scaled[:, 0].min() - 0.5, X_scaled[:, 0].max() + 0.5
y_min, y_max = X_scaled[:, 1].min() - 0.5, X_scaled[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))
grid = np.c_[xx.ravel(), yy.ravel()]

Z1 = model1.predict(grid).reshape(xx.shape)
Z2 = model2.predict(grid).reshape(xx.shape)

points = []
for i in range(len(X_scaled)):
    points.append({
        'x': float(X_scaled[i, 0]),
        'y': float(X_scaled[i, 1]),
        'label': int(y_raw[i]),
        'split': 'train' if i in range(len(X_train)) else 'test'
    })


step = 2
grid_data = {
    'xx': xx[::step, ::step].tolist(),
    'yy': yy[::step, ::step].tolist(),
    'Z1': Z1[::step, ::step].tolist(),
    'Z2': Z2[::step, ::step].tolist(),
}

output = {
    'points': [{'x': float(X_scaled[i,0]), 'y': float(X_scaled[i,1]), 'label': int(y_raw[i])} for i in range(len(X_scaled))],
    'grid': grid_data,
    'history1': hist1,
    'history2': hist2,
    'metrics': {
        'model1': {'train': metrics1_train, 'test': metrics1_test},
        'model2': {'train': metrics2_train, 'test': metrics2_test},
    }
}

import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

target_names = iris.target_names


ax1.contourf(xx[::step, ::step], yy[::step, ::step], Z1[::step, ::step], alpha=0.3, cmap='brg')
scatter1 = ax1.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_raw, cmap='brg', edgecolors='k')
ax1.set_title(f"Модель 1 (Без скрытых слоев)\nTest Acc: {metrics1_test['accuracy']:.2f}")
ax1.set_xlabel("Длина чашелистика (scaled)")
ax1.set_ylabel("Ширина чашелистика (scaled)")


ax2.contourf(xx[::step, ::step], yy[::step, ::step], Z2[::step, ::step], alpha=0.3, cmap='brg')
ax2.scatter(X_scaled[:, 0], X_scaled[:, 1], c=y_raw, cmap='brg', edgecolors='k')
ax2.set_title(f"Модель 2 (2 скрытых слоя x 10)\nTest Acc: {metrics2_test['accuracy']:.2f}")
ax2.set_xlabel("Длина чашелистика (scaled)")


handles, labels = scatter1.legend_elements()
fig.legend(handles, target_names, loc="lower center", ncol=3, bbox_transform=fig.transFigure)

plt.tight_layout()
plt.savefig('decision_boundaries.png')
plt.show()

print(f"Model1 test accuracy: {metrics1_test['accuracy']:.4f}")
print(f"Model2 test accuracy: {metrics2_test['accuracy']:.4f}")
print(json.dumps({'metrics': output['metrics']}, indent=2))
