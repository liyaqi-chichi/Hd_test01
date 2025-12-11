"""
模型训练模块
包含训练循环、验证、模型保存等功能
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import numpy as np
from tqdm import tqdm
import os
import matplotlib.pyplot as plt


class Trainer:
    """
    训练器类
    封装训练过程中的所有功能
    """

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model
        self.device = device
        self.model.to(self.device)

        # 损失函数：交叉熵损失
        # 为什么用交叉熵？适用于多分类问题，与Softmax配合使用
        self.criterion = nn.CrossEntropyLoss()

        # 优化器：Adam
        # 为什么用Adam？自适应学习率，通常比SGD收敛更快
        self.optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 学习率调度器
        # 为什么需要调度器？训练后期降低学习率，帮助模型收敛到更优点
        self.scheduler = StepLR(self.optimizer, step_size=5, gamma=0.7)

        # 记录训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []

    def train_epoch(self, train_loader):
        """训练一个epoch"""
        self.model.train()  # 设置为训练模式
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc="训练中")
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)

            # 梯度清零
            # 为什么需要清零？防止梯度累积
            self.optimizer.zero_grad()

            # 前向传播
            output = self.model(data)

            # 计算损失
            loss = self.criterion(output, target)

            # 反向传播
            # 计算梯度
            loss.backward()

            # 更新参数
            self.optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

            # 更新进度条
            pbar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * correct / total
            })

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total

        return epoch_loss, epoch_acc

    def validate(self, val_loader):
        """验证模型"""
        self.model.eval()  # 设置为评估模式
        val_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():  # 不计算梯度，节省内存
            for data, target in val_loader:
                data, target = data.to(self.device), target.to(self.device)

                # 前向传播
                output = self.model(data)

                # 计算损失
                val_loss += self.criterion(output, target).item()

                # 统计准确率
                _, predicted = output.max(1)
                total += target.size(0)
                correct += predicted.eq(target).sum().item()

        val_loss /= len(val_loader)
        val_acc = 100. * correct / total

        return val_loss, val_acc

    def train(self, train_loader, val_loader, epochs=10, save_path='models/best_model.pth'):
        """完整训练过程"""
        best_val_acc = 0.0

        print(f"使用设备: {self.device}")
        print(f"开始训练，共{epochs}个epoch...")

        for epoch in range(1, epochs + 1):
            print(f"\nEpoch {epoch}/{epochs}")
            print("-" * 50)

            # 训练
            train_loss, train_acc = self.train_epoch(train_loader)

            # 验证
            val_loss, val_acc = self.validate(val_loader)

            # 更新学习率
            self.scheduler.step()

            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)

            # 打印结果
            print(f"训练集 - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%")
            print(f"验证集 - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")
            print(f"学习率: {self.optimizer.param_groups[0]['lr']:.6f}")

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                self.save_model(save_path)
                print(f"保存最佳模型，验证准确率: {val_acc:.2f}%")

        print(f"\n训练完成！最佳验证准确率: {best_val_acc:.2f}%")

    def save_model(self, path):
        """保存模型"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }, path)
        print(f"模型已保存到: {path}")

    def load_model(self, path):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"从 {path} 加载模型")

    def plot_training_history(self):
        """绘制训练历史"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # 绘制损失曲线
        axes[0].plot(self.train_losses, label='训练损失')
        axes[0].plot(self.val_losses, label='验证损失')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('损失')
        axes[0].set_title('训练和验证损失')
        axes[0].legend()
        axes[0].grid(True)

        # 绘制准确率曲线
        axes[1].plot(self.train_accs, label='训练准确率')
        axes[1].plot(self.val_accs, label='验证准确率')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('准确率 (%)')
        axes[1].set_title('训练和验证准确率')
        axes[1].legend()
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()


def train_simple_model():
    """训练简单模型的完整流程"""
    from data_loader import load_mnist_data
    from model import SimpleCNN

    # 加载数据
    train_loader, val_loader, test_loader, input_shape = load_mnist_data(batch_size=64)

    # 创建模型
    model = SimpleCNN()

    # 创建训练器
    trainer = Trainer(model)

    # 训练模型
    trainer.train(train_loader, val_loader, epochs=10, save_path='models/simple_cnn.pth')

    # 绘制训练历史
    trainer.plot_training_history()

    return trainer, test_loader


if __name__ == "__main__":
    trainer, test_loader = train_simple_model()