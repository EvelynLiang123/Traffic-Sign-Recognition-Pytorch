import os
import pandas as pd
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from importlib.machinery import SourceFileLoader

# 项目路径
project_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN"
data_path = os.path.join(project_path, "data", "archive")

# 加载CNN模型结构
model_module = SourceFileLoader(
    "cnn_model",
    os.path.join(project_path, "04_cnn_model.py")
).load_module()

TrafficSignCNN = model_module.TrafficSignCNN


# 定义测试数据集
class TrafficSignDataset(Dataset):

    def __init__(self, csv_file):
        self.data = pd.read_csv(csv_file)

        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        image_path = os.path.join(data_path, row["Path"])
        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)
        label = int(row["Label"])

        return image, label


# 加载测试集
test_dataset = TrafficSignDataset(
    os.path.join(data_path, "test_10classes.csv")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# 加载训练好的CNN模型
model = TrafficSignCNN()

model.load_state_dict(
    torch.load(
        os.path.join(project_path, "traffic_sign_cnn.pth"),
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# 保存真实标签和预测标签
true_labels = []
pred_labels = []

print("开始生成混淆矩阵...")

with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        true_labels.extend(labels.tolist())
        pred_labels.extend(predictions.tolist())

# 计算混淆矩阵
cm = confusion_matrix(
    true_labels,
    pred_labels,
    labels=list(range(10))
)

# 绘制混淆矩阵
fig, ax = plt.subplots(figsize=(9, 8))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=list(range(10))
)

disp.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=False
)

plt.title("CNN Traffic Sign Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")

plt.savefig(
    os.path.join(project_path, "confusion_matrix.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("混淆矩阵生成成功！")
print("图片已保存为 confusion_matrix.png")