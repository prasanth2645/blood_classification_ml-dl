import os
import json
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import random
random.seed(42)
np.random.seed(42)
# Artifact folders
ART_ML = "artifacts_ml"
ART_DL_resnet = "artifacts_dl_resnet"
ART_DL_cnn = "artifacts_dl_cnn"
ART_FUSION = "artifacts_novel_fusion"
for d in [ART_ML, ART_DL_TORCH, ART_FUSION]:os.makedirs(d, exist_ok=True)
# Load Data
X_train = np.load("X_train.npy")
X_test  = np.load("X_test.npy")
y_train = np.load("y_train.npy")
y_test  = np.load("y_test.npy")
print(f"Data loaded: X_train={X_train.shape}, X_test={X_test.shape}, "
      f"y_train={y_train.shape}, y_test={y_test.shape}")
num_classes = len(np.unique(y_train))
img_shape = X_train.shape[1:]
# Save Metrics + Confusion Matrix
def save_metrics_and_cm(y_true, y_pred, out_dir, base_name, cm_cmap="Blues"):
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred, output_dict=True)
    metrics = {"accuracy": float(acc), "classification_report": report}
    with open(os.path.join(out_dir, f"{base_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap=cm_cmap)
    plt.title(f"{base_name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{base_name}_cm.jpg"))
    plt.close()
    return acc

# 1) ML MODELS: SVM + RANDOM FOREST 
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import joblib

# Convert to grayscale
X_train_gray = np.dot(X_train[..., :3], [0.299, 0.587, 0.114])
X_test_gray  = np.dot(X_test[...,  :3], [0.299, 0.587, 0.114])

def extract_hog_batch(images):
    feats = []
    for img in images:
        f = hog(img, orientations=9, pixels_per_cell=(8,8),
                cells_per_block=(2,2), block_norm='L2-Hys',
                transform_sqrt=True, feature_vector=True)
        feats.append(f)
    return np.array(feats)

print("Extracting HOG features ...")
X_train_hog = extract_hog_batch(X_train_gray)
X_test_hog  = extract_hog_batch(X_test_gray)
print("HOG shapes:", X_train_hog.shape, X_test_hog.shape)

scaler_hog = StandardScaler()
X_train_hog = scaler_hog.fit_transform(X_train_hog)
X_test_hog  = scaler_hog.transform(X_test_hog)

# ---- SVM ----
print("Training SVM (RBF) ...")
svm_model = SVC(kernel="rbf", C=5, gamma="scale")
svm_model.fit(X_train_hog, y_train)
y_pred_svm = svm_model.predict(X_test_hog)
acc_svm = save_metrics_and_cm(y_test, y_pred_svm, ART_ML, "SVM_HOG")
joblib.dump(svm_model, os.path.join(ART_ML, "svm_hog_model.pkl"))

# ---- Random Forest ----
print("Training Random Forest ...")
rf_model = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
rf_model.fit(X_train_hog, y_train)
y_pred_rf = rf_model.predict(X_test_hog)
acc_rf = save_metrics_and_cm(y_test, y_pred_rf, ART_ML, "RF_HOG")
joblib.dump(rf_model, os.path.join(ART_ML, "rf_hog_model.pkl"))

joblib.dump(scaler_hog, os.path.join(ART_ML, "hog_scaler.pkl"))

# 2) DEEP LEARNING MODEL: PYTORCH RESNET18
print("2) Training PyTorch ResNet18")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# Convert to CHW for PyTorch
X_train_t = torch.tensor(X_train.transpose(0,3,1,2), dtype=torch.float32)
X_test_t  = torch.tensor(X_test.transpose(0,3,1,2),  dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.long)
y_test_t  = torch.tensor(y_test,  dtype=torch.long)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=64, shuffle=True)
test_loader  = DataLoader(TensorDataset(X_test_t,  y_test_t),  batch_size=64, shuffle=False)

# Load ResNet18
resnet = models.resnet18(weights="IMAGENET1K_V1")
resnet.fc = nn.Linear(resnet.fc.in_features, num_classes)
resnet = resnet.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(resnet.parameters(), lr=1e-4)

EPOCHS = 10
for epoch in range(EPOCHS):
    resnet.train()
    running = 0.0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        out = resnet(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()

        running += loss.item()

    print(f"   Epoch [{epoch+1}/{EPOCHS}] loss: {running/len(train_loader):.4f}")

# Evaluate
resnet.eval()
preds = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(device)
        logits = resnet(xb)
        preds.extend(logits.argmax(1).cpu().numpy())
y_pred_resnet = np.array(preds)

acc_resnet = save_metrics_and_cm(y_test, y_pred_resnet, ART_DL_TORCH, pytorch_resnet18",cm_cmap="Oranges")
torch.save(resnet.state_dict(), os.path.join(ART_DL_TORCH, "pytorch_resnet18.pth"))

# 3) DEEP LEARNING MODEL: PYTORCH CUSTOM CNN
print("3) Training PyTorch Custom CNN")

import torch.nn.functional as F

class TorchCNN(nn.Module):
    def _init_(self, in_ch=3, num_classes=10):
        super()._init_()
        self.conv1 = nn.Conv2d(in_ch, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool  = nn.MaxPool2d(2,2)
        self.gap   = nn.AdaptiveAvgPool2d((4,4))
        self.fc1   = nn.Linear(128*4*4, 256)
        self.fc2   = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = self.gap(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)

torch_cnn = TorchCNN(in_ch=X_train_t.shape[1], num_classes=num_classes).to(device)
optimizer = optim.Adam(torch_cnn.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

EPOCHS = 10
for epoch in range(EPOCHS):
    torch_cnn.train()
    running = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        out = torch_cnn(xb)
        loss = criterion(out, yb)
        loss.backward()
        optimizer.step()
        running += loss.item()

    print(f"   Epoch [{epoch+1}/{EPOCHS}] loss: {running/len(train_loader):.4f}")

# Evaluate
torch_cnn.eval()
preds = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(device)
        logits = torch_cnn(xb)
        preds.extend(logits.argmax(1).cpu().numpy())

y_pred_torch = np.array(preds)
acc_torch = save_metrics_and_cm(y_test, y_pred_torch, ART_DL_TORCH, "pytorch_cnn", cm_cmap="Purples")

torch.save(torch_cnn.state_dict(), os.path.join(ART_DL_TORCH, "pytorch_cnn_model.pth"))

# 4) HYBRID FUSION: RESNET18 deep features + HOG PCA → GradientBoosting
print("4) Hybrid Fusion (ResNet + HOG-PCA → GB)")

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

# Extract deep features from ResNet (use layer before FC)
feature_extractor = models.resnet18(weights=None)
feature_extractor.load_state_dict(resnet.state_dict())
feature_extractor.fc = nn.Identity()
feature_extractor = feature_extractor.to(device)
feature_extractor.eval()

def extract_resnet_feats(X):
    feats = []
    with torch.no_grad():
        for xb in DataLoader(torch.tensor(X.transpose(0,3,1,2), dtype=torch.float32), 
                             batch_size=64):
            xb = xb.to(device)
            f = feature_extractor(xb).cpu().numpy()
            feats.append(f)
    return np.concatenate(feats, axis=0)

deep_train = extract_resnet_feats(X_train)
deep_test  = extract_resnet_feats(X_test)

print("Deep feature shapes:", deep_train.shape, deep_test.shape)

# HOG raw for PCA
def extract_hog_raw(images):
    feats = []
    for img in images:
        f = hog(img, orientations=9, pixels_per_cell=(8,8),
                cells_per_block=(2,2), block_norm='L2-Hys',
                transform_sqrt=True, feature_vector=True)
        feats.append(f)
    return np.array(feats)

hog_train_raw = extract_hog_raw(X_train_gray)
hog_test_raw  = extract_hog_raw(X_test_gray)

pca = PCA(n_components=128, random_state=42)
hog_train_pca = pca.fit_transform(hog_train_raw)
hog_test_pca  = pca.transform(hog_test_raw)

X_train_fused = np.concatenate([deep_train, hog_train_pca], axis=1)
X_test_fused  = np.concatenate([deep_test,  hog_test_pca],  axis=1)

fuse_scaler = StandardScaler()
X_train_fused = fuse_scaler.fit_transform(X_train_fused)
X_test_fused  = fuse_scaler.transform(X_test_fused)

gb = GradientBoostingClassifier(n_estimators=200, random_state=42)
gb.fit(X_train_fused, y_train)
y_pred_fusion = gb.predict(X_test_fused)

acc_fusion = save_metrics_and_cm(y_test, y_pred_fusion, ART_FUSION, "fusion_gb", cm_cmap="Greens")

joblib.dump(gb, os.path.join(ART_FUSION, "fusion_gb_model.pkl"))
joblib.dump(pca, os.path.join(ART_FUSION, "hog_pca_128.pkl"))
joblib.dump(fuse_scaler, os.path.join(ART_FUSION, "fusion_scaler.pkl"))
# 5) SUMMARY
print("\nAccuracy Summary:")
summary = {
    "SVM_HOG": acc_svm,
    "RF_HOG": acc_rf,
    "ResNet18": acc_resnet,
    "PyTorch_CNN": acc_torch,
    "Fusion_GB": acc_fusion
}

for k, v in summary.items():
    print(f"{k:>12}: {v*100:.2f}%")

with open("accuracy_summary.json", "w") as f:
    json.dump(summary, f, indent=4)

print("\nAll done. Models + confusion matrices saved.")