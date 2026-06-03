
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, f1_score, precision_score, recall_score
)
import scipy.ndimage
import time, warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
torch.manual_seed(42)


plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'text.color': '#e6edf3',
    'axes.labelcolor': '#8b949e',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'grid.color': '#21262d',
    'grid.linewidth': 0.8,
    'font.family': 'monospace',
    'axes.titlecolor': '#e6edf3',
})

print("✅ Все библиотеки загружены")
print(f"   PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}")


from sklearn.datasets import load_digits
digits = load_digits()
X_raw = digits.data.astype(np.float32)   # 1797 × 64 (8×8)
y_raw = digits.target


X_28 = []
for img in X_raw:
    img28 = scipy.ndimage.zoom(img.reshape(8, 8), 28/8, order=3)
    X_28.append(np.clip(img28, 0, 16).flatten() / 16.0 * 255.0)
X_28 = np.array(X_28, dtype=np.float32)

# Аугментация: 4× через добавление гауссова шума
def augment(X, y, factor=4):
    Xa, ya = [X.copy()], [y.copy()]
    for _ in range(factor - 1):
        Xa.append(np.clip(X + np.random.normal(0, 8, X.shape).astype(np.float32), 0, 255))
        ya.append(y.copy())
    return np.vstack(Xa), np.concatenate(ya)

from sklearn.utils import shuffle as sk_shuffle
X_aug, y_aug = augment(X_28, y_raw, factor=4)
X_aug, y_aug = sk_shuffle(X_aug, y_aug, random_state=42)

X_train, X_test, y_train, y_test = train_test_split(
    X_aug, y_aug, test_size=0.2, random_state=42, stratify=y_aug)

print(f"📦 Всего примеров:  {len(X_aug)}")
print(f"   Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"   Классы: {np.unique(y_aug)}  |  Распределение: {np.bincount(y_aug)}")


fig, axes = plt.subplots(2, 10, figsize=(15, 3.5))
fig.patch.set_facecolor('#0d1117')
fig.suptitle('MNIST — примеры по классам (строка 1: чистые, строка 2: с шумом)',
             color='#e6edf3', fontsize=11, y=1.02)

class_colors = plt.cm.tab10(np.linspace(0, 1, 10))

for cls in range(10):
    idxs = np.where(y_raw == cls)[0]
    

    ax = axes[0, cls]
    ax.imshow(X_28[idxs[0]].reshape(28, 28), cmap='gray', interpolation='nearest')
    ax.set_title(str(cls), color=class_colors[cls], fontweight='bold', fontsize=12)
    ax.axis('off')
    

    idx_aug = np.where(y_aug == cls)[0][len(idxs)]
    ax2 = axes[1, cls]
    ax2.imshow(X_aug[idx_aug].reshape(28, 28), cmap='gray', interpolation='nearest')
    ax2.axis('off')

plt.tight_layout()
plt.savefig('samples.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()


scaler = StandardScaler()
X_tr_sc = scaler.fit_transform(X_train / 255.0)
X_te_sc = scaler.transform(X_test  / 255.0)

mlp = MLPClassifier(
    hidden_layer_sizes=(512, 256, 128),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=50,
    batch_size=128,
    random_state=42,
    verbose=False,
)

t0 = time.time()
mlp.fit(X_tr_sc, y_train)
mlp_time = time.time() - t0

y_pred_mlp = mlp.predict(X_te_sc)
y_prob_mlp = mlp.predict_proba(X_te_sc)

mlp_acc  = accuracy_score(y_test, y_pred_mlp)
mlp_prec = precision_score(y_test, y_pred_mlp, average='macro')
mlp_rec  = recall_score(y_test, y_pred_mlp, average='macro')
mlp_f1   = f1_score(y_test, y_pred_mlp, average='macro')
mlp_params = sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_)

print(f"✅ MLP обучен за {mlp_time:.1f}с  ({mlp.n_iter_} итераций)")
print(f"   Параметров: {mlp_params:,}")
print(f"   Accuracy:  {mlp_acc:.4f}")
print(f"   Precision: {mlp_prec:.4f}  Recall: {mlp_rec:.4f}  F1: {mlp_f1:.4f}")


fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(mlp.loss_curve_, color='#58a6ff', linewidth=2, label='Train Loss')
ax.set_xlabel('Итерации', fontsize=11)
ax.set_ylabel('Cross-Entropy Loss', fontsize=11)
ax.set_title('MLP — кривая обучения', fontsize=13, fontweight='bold', color='#e6edf3')
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('mlp_loss.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()
print(f"Loss: {mlp.loss_curve_[0]:.4f} → {mlp.loss_curve_[-1]:.4f}")


class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Свёрточный экстрактор признаков
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),  # → 6×28×28
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),      # → 6×14×14
            nn.Conv2d(6, 16, kernel_size=5),             # → 16×10×10
            nn.Tanh(),
            nn.AvgPool2d(kernel_size=2, stride=2),       # → 16×5×5
        )
        # Классификатор
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120), nn.Tanh(),
            nn.Linear(120, 84),         nn.Tanh(),
            nn.Linear(84, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x).view(x.size(0), -1))

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


model = LeNet()
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)

print(f"🏗️  LeNet архитектура:")
print(model)
print(f"\n   Параметров: {model.count_params():,}")
print(f"   Устройство: {device}")


# Подготовка тензоров
X_tr_t = torch.tensor(X_train / 255., dtype=torch.float32).view(-1, 1, 28, 28).to(device)
X_te_t = torch.tensor(X_test  / 255., dtype=torch.float32).view(-1, 1, 28, 28).to(device)
y_tr_t = torch.tensor(y_train, dtype=torch.long).to(device)
y_te_t = torch.tensor(y_test,  dtype=torch.long).to(device)

train_dl = DataLoader(TensorDataset(X_tr_t, y_tr_t), batch_size=64, shuffle=True)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
EPOCHS = 20

t0 = time.time()
for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    ep_loss, ep_corr = 0.0, 0
    for xb, yb in train_dl:
        optimizer.zero_grad()
        out  = model(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        ep_loss += loss.item() * len(xb)
        ep_corr += (out.argmax(1) == yb).sum().item()
    scheduler.step()

    # --- Validate ---
    model.eval()
    with torch.no_grad():
        vo  = model(X_te_t)
        vl  = criterion(vo, y_te_t).item()
        va  = (vo.argmax(1) == y_te_t).float().mean().item()

    tl = ep_loss / len(X_train)
    ta = ep_corr / len(X_train)
    history['train_loss'].append(tl)
    history['train_acc'].append(ta)
    history['val_loss'].append(vl)
    history['val_acc'].append(va)

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"  Epoch {epoch+1:2d}/{EPOCHS} | loss={tl:.4f} acc={ta:.4f} | val_loss={vl:.4f} val_acc={va:.4f}")

cnn_time = time.time() - t0
print(f"\n✅ CNN обучен за {cnn_time:.1f}с")


# Метрики CNN
model.eval()
with torch.no_grad():
    y_pred_cnn = model(X_te_t).argmax(1).cpu().numpy()

cnn_acc  = accuracy_score(y_test, y_pred_cnn)
cnn_prec = precision_score(y_test, y_pred_cnn, average='macro')
cnn_rec  = recall_score(y_test, y_pred_cnn, average='macro')
cnn_f1   = f1_score(y_test, y_pred_cnn, average='macro')

print(f"   Accuracy:  {cnn_acc:.4f}")
print(f"   Precision: {cnn_prec:.4f}  Recall: {cnn_rec:.4f}  F1: {cnn_f1:.4f}")


# Кривые обучения CNN
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))

epochs = range(1, EPOCHS + 1)

ax1.plot(epochs, history['train_loss'], color='#ff7b72', linewidth=2, label='Train')
ax1.plot(epochs, history['val_loss'],   color='#58a6ff', linewidth=2, label='Validation', linestyle='--')
ax1.set_title('Loss', fontsize=13, fontweight='bold')
ax1.set_xlabel('Эпоха'); ax1.set_ylabel('Cross-Entropy')
ax1.legend(); ax1.grid(True, alpha=0.3)

ax2.plot(epochs, history['train_acc'], color='#3fb950', linewidth=2, label='Train')
ax2.plot(epochs, history['val_acc'],   color='#d2a8ff', linewidth=2, label='Validation', linestyle='--')
ax2.set_title('Accuracy', fontsize=13, fontweight='bold')
ax2.set_xlabel('Эпоха'); ax2.set_ylabel('Accuracy')
ax2.legend(); ax2.grid(True, alpha=0.3)

fig.suptitle('LeNet — кривые обучения', fontsize=14, fontweight='bold', color='#e6edf3', y=1.02)
plt.tight_layout()
plt.savefig('cnn_curves.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(14, 6))
cmap = sns.diverging_palette(220, 20, as_cmap=True)

for ax, y_pred, title, accent in [
    (axes[0], y_pred_mlp, 'MLP (scikit-learn)', '#58a6ff'),
    (axes[1], y_pred_cnn, 'LeNet (PyTorch)',    '#3fb950'),
]:
    cm = confusion_matrix(y_test, y_pred)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    sns.heatmap(cm_pct, annot=cm, fmt='d', ax=ax,
                cmap='YlOrRd', linewidths=0.5, linecolor='#21262d',
                cbar_kws={'shrink': 0.8},
                annot_kws={'size': 12, 'weight': 'bold', 'color': '#e6edf3'})

    ax.set_title(f'{title}\nAccuracy: {accuracy_score(y_test, y_pred):.4f}',
                 fontsize=12, fontweight='bold', color=accent, pad=12)
    ax.set_xlabel('Предсказанный класс', fontsize=10)
    ax.set_ylabel('Истинный класс', fontsize=10)
    ax.set_xticklabels([str(i) for i in range(10)])
    ax.set_yticklabels([str(i) for i in range(10)], rotation=0)

plt.suptitle('Матрицы ошибок (числа = количество, цвет = % от класса)',
             fontsize=13, y=1.02, color='#e6edf3')
plt.tight_layout()
plt.savefig('confusion.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()


report_mlp = classification_report(y_test, y_pred_mlp, output_dict=True)
report_cnn = classification_report(y_test, y_pred_cnn, output_dict=True)

classes = [str(i) for i in range(10)]
f1_mlp  = [report_mlp[c]['f1-score'] for c in classes]
f1_cnn  = [report_cnn[c]['f1-score'] for c in classes]

x = np.arange(10)
w = 0.35

fig, ax = plt.subplots(figsize=(12, 5))
bars1 = ax.bar(x - w/2, f1_mlp, w, label=f'MLP  (avg={mlp_f1:.4f})',
               color='#58a6ff', alpha=0.85, edgecolor='#0d1117')
bars2 = ax.bar(x + w/2, f1_cnn,  w, label=f'CNN  (avg={cnn_f1:.4f})',
               color='#3fb950', alpha=0.85, edgecolor='#0d1117')

ax.set_xlabel('Класс (цифра)', fontsize=11)
ax.set_ylabel('F1-Score', fontsize=11)
ax.set_title('F1-Score по классам: MLP vs CNN', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'"{i}"' for i in range(10)])
ax.set_ylim(0.9, 1.02)
ax.axhline(y=1.0, color='white', linewidth=0.5, linestyle=':', alpha=0.5)
ax.legend(fontsize=11); ax.grid(True, axis='y', alpha=0.3)

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
            f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=7, color='#8b949e')

plt.tight_layout()
plt.savefig('f1_per_class.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()


print("=" * 62)
print(f"{'Метрика':<20} {'MLP':>18} {'CNN (LeNet)':>18}")
print("=" * 62)
for name, v1, v2 in [
    ("Accuracy",        mlp_acc,    cnn_acc),
    ("Precision (mac)", mlp_prec,   cnn_prec),
    ("Recall (macro)",  mlp_rec,    cnn_rec),
    ("F1 (macro)",      mlp_f1,     cnn_f1),
]:
    winner = "  ← ✓" if v1 > v2 else ("  ← ✓" if v2 > v1 else "  =")
    v2_str = f"{v2:.4f}{winner if v2 >= v1 else ''}"
    v1_str = f"{v1:.4f}{winner if v1 > v2 else ''}"
    print(f"{name:<20} {v1_str:>18} {v2_str:>18}")
print("-" * 62)
print(f"{'Кол-во параметров':<20} {mlp_params:>18,} {model.count_params():>18,}")
print(f"{'Время обучения, с':<20} {mlp_time:>18.1f} {cnn_time:>18.1f}")
print(f"{'Тип входа':<20} {'вектор 784':>18} {'матрица 1×28×28':>18}")
print("=" * 62)


categories = ['Accuracy', 'Precision', 'Recall', 'F1', 'Скорость\n(норм.)', 'Компакт.\n(норм.)']
N = len(categories)

mlp_speed = 1 - mlp_time / (mlp_time + cnn_time)
cnn_speed = 1 - cnn_time / (mlp_time + cnn_time)
mlp_compact = 1 - mlp_params / (mlp_params + model.count_params())
cnn_compact = 1 - model.count_params() / (mlp_params + model.count_params())

vals_mlp = [mlp_acc, mlp_prec, mlp_rec, mlp_f1, mlp_speed, mlp_compact]
vals_cnn = [cnn_acc, cnn_prec, cnn_rec, cnn_f1, cnn_speed, cnn_compact]

angles = [n / float(N) * 2 * np.pi for n in range(N)]
angles += angles[:1]
vals_mlp += vals_mlp[:1]
vals_cnn += vals_cnn[:1]

fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
fig.patch.set_facecolor('#0d1117')
ax.set_facecolor('#161b22')

ax.plot(angles, vals_mlp, 'o-', linewidth=2.5, color='#58a6ff', label='MLP')
ax.fill(angles, vals_mlp, alpha=0.25, color='#58a6ff')
ax.plot(angles, vals_cnn, 's-', linewidth=2.5, color='#3fb950', label='CNN (LeNet)')
ax.fill(angles, vals_cnn, alpha=0.25, color='#3fb950')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, color='#e6edf3')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2','0.4','0.6','0.8','1.0'], fontsize=8, color='#8b949e')
ax.grid(color='#30363d', linewidth=0.8)
ax.legend(loc='upper right', bbox_to_anchor=(1.35, 1.1), fontsize=12)
ax.set_title('Радарный профиль моделей', pad=20,
             fontsize=14, fontweight='bold', color='#e6edf3')

plt.tight_layout()
plt.savefig('radar.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()


# Найти примеры, где модели расходятся
wrong_mlp = np.where(y_pred_mlp != y_test)[0]
wrong_cnn = np.where(y_pred_cnn != y_test)[0]
both_wrong = np.intersect1d(wrong_mlp, wrong_cnn)
only_mlp_wrong = np.setdiff1d(wrong_mlp, wrong_cnn)

print(f"Ошибок MLP:  {len(wrong_mlp)}")
print(f"Ошибок CNN:  {len(wrong_cnn)}")
print(f"Оба ошиблись: {len(both_wrong)}")
print(f"Только MLP ошибся: {len(only_mlp_wrong)}")

# Показать ошибки
n_show = min(12, len(both_wrong))
if n_show > 0:
    fig, axes = plt.subplots(2, n_show, figsize=(n_show * 1.4, 3.5))
    fig.suptitle('Ошибки обеих моделей — истина / предсказание MLP / предсказание CNN',
                 color='#e6edf3', fontsize=10)
    for i, idx in enumerate(both_wrong[:n_show]):
        img = X_test[idx].reshape(28, 28)
        axes[0, i].imshow(img, cmap='gray')
        axes[0, i].set_title(
            f'true: {y_test[idx]}', fontsize=9,
            color='#e6edf3', pad=2)
        axes[0, i].axis('off')
        
        axes[1, i].imshow(img, cmap='gray')
        axes[1, i].set_title(
            f'M:{y_pred_mlp[idx]} C:{y_pred_cnn[idx]}',
            fontsize=8, color='#ff7b72', pad=2)
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('errors.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
    plt.show()


# Фильтры первого свёрточного слоя
filters = model.features[0].weight.data.cpu().numpy()  # shape: (6, 1, 5, 5)

fig, axes = plt.subplots(1, 6, figsize=(12, 2.5))
fig.suptitle('Веса 6 фильтров первого слоя Conv2d (5×5)', 
             color='#e6edf3', fontsize=12, y=1.02)
for i, ax in enumerate(axes):
    flt = filters[i, 0]
    im = ax.imshow(flt, cmap='RdBu_r', vmin=-np.abs(flt).max(), vmax=np.abs(flt).max())
    ax.set_title(f'Filter {i+1}', fontsize=10, color='#8b949e')
    ax.axis('off')
    plt.colorbar(im, ax=ax, shrink=0.8)

plt.tight_layout()
plt.savefig('filters.png', dpi=100, bbox_inches='tight', facecolor='#0d1117')
plt.show()
print("Фильтры обнаруживают: вертикальные/горизонтальные края, диагонали, пятна...")
