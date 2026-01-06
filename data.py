import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
DATA_DIR = r"C:\prasanthMtech\bloodcells_dataset"  
IMG_SIZE = 128
CATEGORIES = [
    'basophil',
    'eosinophil',
    'erythroblast',
    'ig',            
    'lymphocyte',
    'monocyte',
    'neutrophil',
    'platelet'
]
# --- LOAD DATA ---
def load_data():
    data = []
    i=0
    for category in CATEGORIES:
        folder_path = os.path.join(DATA_DIR, category)
        class_label = CATEGORIES.index(category)
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)           
            try:
                img = cv2.imread(img_path)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                print(f'{i} image added')
                i=i+1
                data.append((img, class_label))
            except Exception as e:
                continue
    return data
print("Loading images...")
data = load_data()
print(f"Loaded {len(data)} images from {len(CATEGORIES)} categories.")
# --- SHUFFLE ---
np.random.shuffle(data)
# --- SPLIT FEATURES & LABELS ---
X = []
y = []
for img, label in data:
    X.append(img)
    y.append(label)
X = np.array(X) 
y = np.array(y)
# --- TRAIN-TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Train set:", X_train.shape)
print("Test set:", X_test.shape)
# --- SAVE FOR REUSE ---
np.save("X_train.npy", X_train)
np.save("X_test.npy", X_test)
np.save("y_train.npy", y_train)
np.save("y_test.npy", y_test)
