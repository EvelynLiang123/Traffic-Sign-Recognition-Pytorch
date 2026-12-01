import os
import pandas as pd
import torch

from PIL import Image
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

# 加载训练好的模型
model = TrafficSignCNN()

model.load_state_dict(
    torch.load(
        os.path.join(project_path, "traffic_sign_cnn.pth"),
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# 读取测试集
test_df = pd.read_csv(
    os.path.join(data_path, "test_10classes.csv")
)

# 选择一张图片（修改这里的数字即可切换图片）
image_index = 1

row = test_df.iloc[image_index]

image_path = os.path.join(data_path, row["Path"])

image = Image.open(image_path).convert("RGB")

# 图片预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor()
])

image_tensor = transform(image).unsqueeze(0)

# CNN预测
with torch.no_grad():
    output = model(image_tensor)
    predicted_label = torch.argmax(output, dim=1).item()

# 获取真实标签
true_label = int(row["Label"])

# 原始类别编号
selected_classes = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12]

# 类别名称
class_names = [
    "Speed Limit 30",
    "Speed Limit 50",
    "Speed Limit 60",
    "Speed Limit 70",
    "Speed Limit 80",
    "Speed Limit 100",
    "Speed Limit 120",
    "No Passing",
    "No Passing for Trucks",
    "Priority Road"
]

print("真实类别：", class_names[true_label])
print("预测类别：", class_names[predicted_label])

if predicted_label == true_label:
    print("预测正确！")
else:
    print("预测错误！")

# 保存预测结果图片
from PIL import ImageDraw

result_image = image.copy()
result_image = result_image.resize((400, 400))

# 在图片下方增加文字区域
canvas = Image.new("RGB", (500, 500), "white")
canvas.paste(result_image, (50, 10))

draw = ImageDraw.Draw(canvas)

draw.text(
    (30, 425),
    f"True: {class_names[true_label]}",
    fill="black"
)

draw.text(
    (30, 455),
    f"Predicted: {class_names[predicted_label]}",
    fill="black"
)

save_path = os.path.join(
    project_path,
    "prediction_result.png"
)

canvas.save(save_path)

print("预测结果图片已保存：", save_path)