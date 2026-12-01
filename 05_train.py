import os
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from importlib.machinery import SourceFileLoader

# 项目路径
project_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN"
data_path = os.path.join(project_path, "data", "archive")

# 导入之前创建的CNN模型
model_module = SourceFileLoader(
    "cnn_model",
    os.path.join(project_path, "04_cnn_model.py")
).load_module()

TrafficSignCNN = model_module.TrafficSignCNN


# 自定义交通标志数据集
class TrafficSignDataset(Dataset):

    def __init__(self, csv_file, transform=None):
        self.data = pd.read_csv(csv_file)
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = os.path.join(data_path, row["Path"])
        image = Image.open(image_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        label = int(row["Label"])

        return image, label


# 图片预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# 加载筛选后的训练数据
dataset = TrafficSignDataset(
    os.path.join(data_path, "train_10classes.csv"),
    transform=transform
)

# 划分训练集和验证集（80% / 20%）
train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size

train_dataset, val_dataset = random_split(
    dataset,
    [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)

# 批量加载数据
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print("训练集数量：", len(train_dataset))
print("验证集数量：", len(val_dataset))

# 检查一个批次的数据
images, labels = next(iter(train_loader))

print("图片批次形状：", images.shape)
print("标签批次形状：", labels.shape)

import torch.nn as nn
import torch.optim as optim
import time

# 创建CNN模型
model = TrafficSignCNN()

# 损失函数：交叉熵损失
criterion = nn.CrossEntropyLoss()

# 优化器：Adam
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练轮数
num_epochs = 3

# 保存训练过程中的数据
train_losses = []
train_accuracies = []
val_accuracies = []

print("\n开始训练CNN模型！")

for epoch in range(num_epochs):

    start_time = time.time()

    # ===== 训练阶段 =====
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:

        # 清空上一批次的梯度
        optimizer.zero_grad()

        # 前向传播
        outputs = model(images)

        # 计算损失
        loss = criterion(outputs, labels)

        # 反向传播
        loss.backward()

        # 更新模型参数
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    train_loss = running_loss / total
    train_acc = 100 * correct / total

    # ===== 验证阶段 =====
    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += labels.size(0)
            val_correct += (predicted == labels).sum().item()

    val_acc = 100 * val_correct / val_total

    # 记录训练结果
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    val_accuracies.append(val_acc)

    elapsed = time.time() - start_time

    print(
        f"Epoch [{epoch+1}/{num_epochs}] "
        f"Loss: {train_loss:.4f} "
        f"Train Acc: {train_acc:.2f}% "
        f"Val Acc: {val_acc:.2f}% "
        f"Time: {elapsed:.1f}s",
        flush=True
    )

# 保存训练好的模型
model_path = os.path.join(project_path, "traffic_sign_cnn.pth")

torch.save(model.state_dict(), model_path)

print("\nCNN训练完成！")
print("模型已保存至：", model_path)