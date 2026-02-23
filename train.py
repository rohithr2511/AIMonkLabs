import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_ATTRS = 4
IMG_DIR = "images"
LABEL_FILE = "labels.txt"

# ---------------- Dataset ----------------
class MultiLabelDataset(Dataset):
    def __init__(self, img_dir, label_file, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.samples = []

        with open(label_file, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        skipped = 0

        for line in lines:
            parts = line.split()

            img_name = parts[0]
            attrs = parts[1:]

            img_path = os.path.join(self.img_dir, img_name)

            # ✅ Skip missing images
            if not os.path.exists(img_path):
                skipped += 1
                continue

            labels = []
            mask = []

            for a in attrs:
                if a == "NA":
                    labels.append(0)
                    mask.append(0)
                else:
                    labels.append(int(a))
                    mask.append(1)

            self.samples.append((img_name, labels, mask))

        print(f"Total samples loaded: {len(self.samples)}")
        print(f"Missing images skipped: {skipped}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, labels, mask = self.samples[idx]
        img_path = os.path.join(self.img_dir, img_name)

        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        return (
            image,
            torch.tensor(labels, dtype=torch.float32),
            torch.tensor(mask, dtype=torch.float32),
        )

# ---------------- Transforms ----------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

dataset = MultiLabelDataset(IMG_DIR, LABEL_FILE, transform)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# ---------------- Class Imbalance ----------------
labels_all, masks_all = [], []

for _, lbl, m in dataset:
    labels_all.append(lbl.numpy())
    masks_all.append(m.numpy())

labels_all = np.array(labels_all)
masks_all = np.array(masks_all)

pos = (labels_all * masks_all).sum(axis=0)
neg = ((1 - labels_all) * masks_all).sum(axis=0)

pos_weight = torch.tensor(neg / (pos + 1e-6), dtype=torch.float32).to(DEVICE)

# ---------------- Model ----------------
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, NUM_ATTRS)
model = model.to(DEVICE)

criterion = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pos_weight)
optimizer = optim.Adam(model.parameters(), lr=1e-4)

# ---------------- Training ----------------
losses = []
model.train()

for epoch in range(5):
    for i, (imgs, labels, mask) in enumerate(loader):

        imgs = imgs.to(DEVICE)
        labels = labels.to(DEVICE)
        mask = mask.to(DEVICE)

        outputs = model(imgs)

        loss_raw = criterion(outputs, labels)
        loss = (loss_raw * mask).sum() / mask.sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        print(f"Epoch {epoch} Iter {i} Loss {loss.item():.4f}")

# ---------------- Save Model ----------------
torch.save(model.state_dict(), "model.pth")

# ---------------- Plot ----------------
plt.figure()
plt.plot(losses)
plt.xlabel("iteration_number")
plt.ylabel("training_loss")
plt.title("Aimonk_multilabel_problem")
plt.savefig("loss_curve.png")
plt.show()