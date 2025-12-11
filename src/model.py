"""
神经网络模型定义模块
将构建一个简单的卷积神经网络（CNN）用于MNIST分类
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNN(nn.Module):
    """
    简单的卷积神经网络

    为什么选择CNN而不是全连接网络？
    1. CNN能有效捕捉图像的空间局部特征
    2. 参数共享减少参数量
    3. 对平移、旋转有一定的不变性
    """

    def __init__(self, num_classes=10):
        super(SimpleCNN, self).__init__()

        # 卷积层1: 输入通道1（灰度图），输出通道32
        # 为什么要用卷积层？提取图像的局部特征
        self.conv1 = nn.Conv2d(
            in_channels=1,  # 输入通道数（灰度图）
            out_channels=32,  # 输出通道数（特征图数量）
            kernel_size=3,  # 卷积核大小
            padding=1  # 填充，保持特征图大小不变
        )

        # 卷积层2: 32个输入通道，64个输出通道
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)

        # 池化层: 最大池化，2x2窗口
        # 为什么要用池化层？降维，减少计算量，增强特征不变性
        self.pool = nn.MaxPool2d(2, 2)

        # Dropout层: 防止过拟合
        # 为什么需要Dropout？在训练时随机丢弃一些神经元，防止过拟合
        self.dropout = nn.Dropout(0.25)

        # 全连接层1
        # 计算输入特征数量: 经过两次池化，28x28 -> 14x14 -> 7x7
        # 64个通道 * 7 * 7 = 3136
        self.fc1 = nn.Linear(64 * 7 * 7, 128)

        # 全连接层2（输出层）
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        """
        前向传播过程
        定义数据在网络中的流动路径
        """
        # 第一次卷积 + 激活函数 + 池化
        x = self.pool(F.relu(self.conv1(x)))  # [batch, 32, 14, 14]

        # 第二次卷积 + 激活函数 + 池化
        x = self.pool(F.relu(self.conv2(x)))  # [batch, 64, 7, 7]

        # 展平特征图，准备输入全连接层
        x = x.view(-1, 64 * 7 * 7)  # [batch, 3136]

        # Dropout
        x = self.dropout(x)

        # 第一个全连接层 + 激活函数
        x = F.relu(self.fc1(x))  # [batch, 128]

        # 输出层（不使用激活函数，因为CrossEntropyLoss包含Softmax）
        x = self.fc2(x)  # [batch, 10]

        return x


class ImprovedCNN(nn.Module):
    """
    改进的CNN模型，准确率更高
    添加了批量归一化层
    """

    def __init__(self, num_classes=10):
        super(ImprovedCNN, self).__init__()

        # 卷积块1
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),  # 批量归一化，加速训练
            nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )

        # 卷积块2
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )

        # 全连接层
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 512),
            nn.BatchNorm1d(512),  # 一维批量归一化
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(x.size(0), -1)  # 展平
        x = self.fc(x)
        return x


def test_model():
    """测试模型形状是否正确"""
    model = SimpleCNN()
    print("模型结构:")
    print(model)

    # 创建随机输入测试
    test_input = torch.randn(1, 1, 28, 28)  # [batch, channel, height, width]
    output = model(test_input)

    print(f"\n输入形状: {test_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")

    return model


if __name__ == "__main__":
    model = test_model()