"""
数据加载和预处理模块
功能：下载MNIST数据集，进行数据预处理，创建数据加载器
"""
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt
import numpy as np


def load_mnist_data(batch_size=64, val_ratio=0.1):
    """
    加载MNIST数据集并创建数据加载器

    参数：
    batch_size: 每个批次的样本数
    val_ratio: 验证集占训练集的比例

    返回：
    train_loader, val_loader, test_loader, input_shape
    """

    # 数据预处理
    # 为什么要做这些预处理？
    # 1. ToTensor(): 将PIL图像或numpy数组转换为PyTorch张量，并将像素值从[0,255]缩放到[0,1]
    # 2. Normalize(): 标准化数据，使数据均值为0，标准差为1，有助于模型更快收敛
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))  # MNIST的均值和标准差
    ])

    # 下载训练集
    # 为什么需要下载？MNIST数据集是标准数据集，torchvision提供了便捷的下载方式
    train_dataset = datasets.MNIST(
        root='./data',  # 数据保存路径
        train=True,  # 下载训练集
        download=True,  # 如果不存在则下载
        transform=transform  # 应用预处理
    )

    # 下载测试集
    test_dataset = datasets.MNIST(
        root='./data',
        train=False,  # 下载测试集
        download=True,
        transform=transform
    )

    # 划分训练集和验证集
    # 为什么需要验证集？用于在训练过程中监控模型性能，防止过拟合
    val_size = int(val_ratio * len(train_dataset))
    train_size = len(train_dataset) - val_size

    train_dataset, val_dataset = random_split(
        train_dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)  # 设置随机种子保证可重复性
    )

    # 创建数据加载器
    # DataLoader的作用：批量加载数据，打乱数据顺序，支持多进程加载
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,  # 打乱训练数据
        num_workers=2  # 使用2个子进程加载数据
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,  # 验证集不需要打乱
        num_workers=2
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # 测试集不需要打乱
        num_workers=2
    )

    # 获取输入形状（用于模型构建）
    sample_data, _ = next(iter(train_loader))
    input_shape = sample_data.shape[1:]  # [1, 28, 28]

    print(f"训练集大小: {len(train_dataset)}")
    print(f"验证集大小: {len(val_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"输入形状: {input_shape}")

    return train_loader, val_loader, test_loader, input_shape


def visualize_samples(data_loader, num_samples=10):
    """
    可视化数据样本
    帮助我们理解数据和标签
    """
    data_iter = iter(data_loader)
    images, labels = next(data_iter)

    fig, axes = plt.subplots(1, num_samples, figsize=(15, 3))

    for i in range(num_samples):
        # 从[1, 28, 28]转换为[28, 28]用于显示
        img = images[i].squeeze().numpy()
        axes[i].imshow(img, cmap='gray')
        axes[i].set_title(f"标签: {labels[i].item()}")
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()

    return images, labels


if __name__ == "__main__":
    # 测试数据加载
    train_loader, val_loader, test_loader, input_shape = load_mnist_data()
    print("数据加载完成！")

    # 可视化样本
    images, labels = visualize_samples(train_loader)