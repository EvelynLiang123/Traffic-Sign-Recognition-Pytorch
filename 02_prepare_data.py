import pandas as pd
import os

# 数据集路径
data_path = r"D:\Study\Tri1\Pytorch\FINAL\Project4F\TrafficSignCNN\data\archive"

# 读取训练集和测试集标签
train_df = pd.read_csv(os.path.join(data_path, "Train.csv"))
test_df = pd.read_csv(os.path.join(data_path, "Test.csv"))

# 查看数据集规模
print("训练集图片数量：", len(train_df))
print("测试集图片数量：", len(test_df))

# 查看交通标志类别
print("交通标志类别数量：", train_df["ClassId"].nunique())

# 查看每个类别有多少张训练图片
print("\n各类别图片数量：")
print(train_df["ClassId"].value_counts().sort_index())

# 选择10类交通标志
selected_classes = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12]

# 筛选训练集和测试集
train_selected = train_df[
    train_df["ClassId"].isin(selected_classes)
].copy()

test_selected = test_df[
    test_df["ClassId"].isin(selected_classes)
].copy()

# 将原始类别编号映射为0~9
class_mapping = {
    old_id: new_id
    for new_id, old_id in enumerate(selected_classes)
}

train_selected["Label"] = train_selected["ClassId"].map(class_mapping)
test_selected["Label"] = test_selected["ClassId"].map(class_mapping)

# 保存筛选后的标签
train_selected.to_csv(
    os.path.join(data_path, "train_10classes.csv"),
    index=False
)

test_selected.to_csv(
    os.path.join(data_path, "test_10classes.csv"),
    index=False
)

print("\n筛选后的训练集：", len(train_selected))
print("筛选后的测试集：", len(test_selected))
print("新类别编号：", sorted(train_selected["Label"].unique()))