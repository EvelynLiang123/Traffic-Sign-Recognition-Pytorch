import os
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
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
class TrafficSignTestDataset(Dataset):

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


# 读取测试集
test_dataset = TrafficSignTestDataset(
    os.path.join(data_path, "test_10classes.csv")
)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# 创建模型
model = TrafficSignCNN()

# 加载训练好的模型参数
model.load_state_dict(
    torch.load(
        os.path.join(project_path, "traffic_sign_cnn.pth"),
        map_location="cpu",
        weights_only=True
    )
)

# 切换为评估模式
model.eval()

correct = 0
total = 0

print("\n开始测试CNN模型！")

# 测试过程不需要计算梯度
with torch.no_grad():

    for images, labels in test_loader:

        outputs = model(images)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

# 计算测试准确率
test_accuracy = 100 * correct / total

print("测试图片数量：", total)
print("正确识别数量：", correct)
print(f"测试集准确率：{test_accuracy:.2f}%")