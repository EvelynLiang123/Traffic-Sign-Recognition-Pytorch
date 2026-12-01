import os
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms

# 数据集路径
data_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN\data\archive"

# 读取筛选后的训练集
train_df = pd.read_csv(
    os.path.join(data_path, "train_10classes.csv")
)

# 定义图片预处理方法
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

# 读取第一张图片
image_path = os.path.join(
    data_path,
    train_df.iloc[0]["Path"]
)

image = Image.open(image_path).convert("RGB")

# 图片预处理
processed_image = transform(image)

print("原始图片尺寸：", image.size)
print("处理后张量形状：", processed_image.shape)
print("交通标志类别：", train_df.iloc[0]["Label"])

# 显示处理后的图片
plt.imshow(processed_image.permute(1, 2, 0))
plt.title("Traffic Sign - Preprocessed")
plt.axis("off")
plt.show()