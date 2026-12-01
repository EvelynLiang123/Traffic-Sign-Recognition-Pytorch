import torch
import torch.nn as nn


class TrafficSignCNN(nn.Module):

    def __init__(self):
        super(TrafficSignCNN, self).__init__()

        # 第一个卷积模块
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # 第二个卷积模块
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # 第三个卷积模块
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2)
        )

        # 全连接分类层
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.fc(x)
        return x


# 测试模型
model = TrafficSignCNN()

# 模拟输入一张32×32的RGB图片
test_input = torch.randn(1, 3, 32, 32)

output = model(test_input)

print("CNN模型创建成功！")
print("输入形状：", test_input.shape)
print("输出形状：", output.shape)
print("\n模型结构：")
print(model)