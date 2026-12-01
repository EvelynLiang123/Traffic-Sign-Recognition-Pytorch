import os
import matplotlib.pyplot as plt

# 项目路径
project_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN"

# 三轮训练的实际结果
epochs = [1, 2, 3]

train_losses = [1.9692, 1.0946, 0.5624]
train_acc = [27.38, 60.37, 81.13]
val_acc = [46.86, 74.99, 88.71]

# 图1：损失函数变化
plt.figure(figsize=(7, 5))
plt.plot(epochs, train_losses, marker="o", label="Training Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("CNN Training Loss")
plt.xticks(epochs)
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(project_path, "training_loss.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# 图2：准确率变化
plt.figure(figsize=(7, 5))

plt.plot(
    epochs, train_acc,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    epochs, val_acc,
    marker="s",
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("CNN Training and Validation Accuracy")
plt.xticks(epochs)
plt.ylim(0, 100)
plt.legend()
plt.grid(True)

plt.savefig(
    os.path.join(project_path, "training_accuracy.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("训练曲线绘制完成！")
print("图片已保存到项目文件夹。")