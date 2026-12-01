from torchvision.datasets import GTSRB

# 数据集保存路径
data_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN\data"

# 下载训练集
train_dataset = GTSRB(
    root=data_path,
    split="train",
    download=True
)

print("训练集下载成功！")
print("训练集图片数量：", len(train_dataset))

# 查看第一张图片
image, label = train_dataset[0]

print("第一张图片类别：", label)
print("图片尺寸：", image.size)

image.show()