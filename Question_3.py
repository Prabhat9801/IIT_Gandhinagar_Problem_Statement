"""
q3_train_evaluate.py
 - Uses Dataset/train.csv and Dataset/test.csv
 - Trains a ResNet18 (transfer-learning)
 - Evaluates metrics per-class, confusion matrix, saves visuals to outputs/
 - CPU-friendly defaults. If GPU available, will use it.
"""
import os
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.models as models
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import torchmetrics

BASE = Path.cwd()
DATA = BASE / "Data"
RGB_DIR = DATA / "rgb"
DATASET_DIR = BASE / "Dataset"
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

TRAIN_CSV = DATASET_DIR / "train.csv"
TEST_CSV = DATASET_DIR / "test.csv"
LABEL_MAP = DATASET_DIR / "label_map.csv"

BATCH_SIZE = 32
NUM_EPOCHS = 8
LEARNING_RATE = 1e-4
IMG_SIZE = 128

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ---------------- Dataset -----------------
class PatchDataset(Dataset):
    def __init__(self, df, transform=None, img_dir=RGB_DIR):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.img_dir = Path(img_dir)
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.img_dir / row['filename']
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = int(row['label_idx'])
        return img, label, str(row['filename'])

# transforms
train_tf = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomRotation(15),
    T.ColorJitter(0.1,0.1,0.1,0.05),
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
val_tf = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def load_data():
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    # label_idx must exist
    if 'label_idx' not in train_df.columns:
        # create mapping from label_map
        label_map = pd.read_csv(LABEL_MAP, index_col=0)['idx'].to_dict()
        train_df['label_idx'] = train_df['label_name'].map(label_map)
        test_df['label_idx'] = test_df['label_name'].map(label_map)
    train_ds = PatchDataset(train_df, transform=train_tf)
    test_ds = PatchDataset(test_df, transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    return train_loader, test_loader, train_df, test_df

# ---------------- Model -----------------
def build_model(num_classes):
    model = models.resnet18(pretrained=True)
    # replace final fc
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

# ---------------- Train/Eval -----------------
def train_one_epoch(model, loader, opt, loss_fn):
    model.train()
    running_loss = 0.0
    for images, labels, _ in loader:
        images = images.to(device); labels = labels.to(device)
        opt.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        opt.step()
        running_loss += loss.item() * images.size(0)
    return running_loss / len(loader.dataset)

def evaluate(model, loader, label_names):
    model.eval()
    preds = []
    trues = []
    filenames = []
    probs = []
    with torch.no_grad():
        for images, labels, fnames in loader:
            images = images.to(device)
            outputs = model(images)
            p = torch.softmax(outputs, dim=1).cpu().numpy()
            pred = p.argmax(axis=1)
            preds.extend(pred.tolist())
            trues.extend(labels.numpy().tolist())
            filenames.extend(fnames)
            probs.extend(p.max(axis=1).tolist())
    # metrics
    cm = confusion_matrix(trues, preds, labels=list(range(len(label_names))))
    report = classification_report(trues, preds, target_names=label_names, zero_division=0, output_dict=True)
    acc = accuracy_score(trues, preds)
    return cm, report, acc, preds, trues, filenames, probs

def plot_confusion(cm, label_names):
    plt.figure(figsize=(8,6))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=label_names, yticklabels=label_names, cmap='Blues')
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=150)
    plt.close()
    print("Saved confusion_matrix.png")

def save_examples(preds, trues, filenames, probs, label_names):
    # collect 5 correct and 5 incorrect
    correct = []
    incorrect = []
    for p,t,f,pr in zip(preds, trues, filenames, probs):
        if p==t and len(correct) < 5:
            correct.append((f,p,t,pr))
        if p!=t and len(incorrect) < 5:
            incorrect.append((f,p,t,pr))
    # plot
    def plot_list(lst, title, fname):
        n = len(lst)
        if n==0: return
        cols = min(5,n)
        plt.figure(figsize=(cols*3, 3))
        for i,(f,p,t,pr) in enumerate(lst):
            img = Image.open(RGB_DIR / f).convert("RGB")
            plt.subplot(1,cols,i+1)
            plt.imshow(img)
            plt.axis('off')
            plt.title(f"P:{label_names[p]}\nT:{label_names[t]}\nPr:{pr:.2f}")
        plt.suptitle(title)
        plt.tight_layout()
        plt.savefig(OUT / fname, dpi=150)
        plt.close()
    plot_list(correct, "Correct predictions (up to 5)", "correct_examples.png")
    plot_list(incorrect, "Incorrect predictions (up to 5)", "incorrect_examples.png")
    print("Saved example images.")

def main():
    train_loader, test_loader, train_df, test_df = load_data()
    label_names = sorted(train_df['label_name'].unique())
    # ensure label order consistent with label_idx mapping
    label_map = {lab:int(idx) for lab,idx in pd.read_csv(DATASET_DIR / "label_map.csv", index_col=0)['idx'].items()}
    inv_map = {v:k for k,v in label_map.items()}
    label_names = [inv_map[i] for i in range(len(inv_map))]
    num_classes = len(label_names)
    model = build_model(num_classes).to(device)

    # loss with class weights if desired
    # compute class weights from train_df
    counts = train_df['label_idx'].value_counts().sort_index()
    weights = torch.tensor((1.0 / (counts + 1e-6)).values, dtype=torch.float).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best_acc = 0.0
    for epoch in range(NUM_EPOCHS):
        tr_loss = train_one_epoch(model, train_loader, opt, loss_fn)
        cm, report, acc, preds, trues, filenames, probs = evaluate(model, test_loader, label_names)
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}: TrainLoss={tr_loss:.4f}, TestAcc={acc:.4f}")
        # small print per-class F1
        for i,lab in enumerate(label_names):
            f1 = report.get(lab, {}).get('f1-score', 0.0)
            print(f"  {lab} - F1: {f1:.3f}")
        # save best
        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), OUT / "best_resnet18.pth")
            print("Saved best model.")
    # final evaluation + visuals
    cm, report, acc, preds, trues, filenames, probs = evaluate(model, test_loader, label_names)
    # save classification report to CSV
    rep_df = pd.DataFrame(report).T
    rep_df.to_csv(OUT / "classification_report.csv")
    print("Saved classification report.")
    plot_confusion(cm, label_names)
    save_examples(preds, trues, filenames, probs, label_names)

if __name__ == "__main__":
    main()
