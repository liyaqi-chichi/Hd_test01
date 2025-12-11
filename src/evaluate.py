"""
模型评估模块
评估模型在测试集上的性能，可视化结果
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from torch.utils.data import DataLoader
from data_loader import load_mnist_data
from model import SimpleCNN, ImprovedCNN
from train import Trainer
import itertools


def evaluate_model(model, test_loader, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    评估模型在测试集上的性能
    """
    model.to(device)
    model.eval()  # 设置为评估模式

    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)

            # 前向传播
            output = model(data)

            # 获取预测结果
            probs = torch.softmax(output, dim=1)  # 转换为概率
            _, predicted = output.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    # 计算准确率
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    accuracy = (all_preds == all_targets).mean() * 100

    print(f"测试集准确率: {accuracy:.2f}%")

    return all_preds, all_targets, all_probs, accuracy


def plot_confusion_matrix(preds, targets, class_names=None):
    """
    绘制混淆矩阵
    帮助我们了解模型在哪些类别上容易混淆
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    # 计算混淆矩阵
    cm = confusion_matrix(targets, preds)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('预测标签')
    plt.ylabel('真实标签')
    plt.title('混淆矩阵')
    plt.show()

    return cm


def visualize_predictions(model, test_loader, num_samples=20, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """
    可视化预测结果
    正确和错误的预测都显示
    """
    model.to(device)
    model.eval()

    # 收集样本
    correct_samples = []
    incorrect_samples = []

    with torch.no_grad():
        for data, target in test_loader:
            if len(correct_samples) >= num_samples and len(incorrect_samples) >= num_samples:
                break

            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = output.max(1)

            for i in range(len(data)):
                if predicted[i] == target[i] and len(correct_samples) < num_samples:
                    correct_samples.append((data[i].cpu(), target[i].cpu(), predicted[i].cpu()))
                elif predicted[i] != target[i] and len(incorrect_samples) < num_samples:
                    incorrect_samples.append((data[i].cpu(), target[i].cpu(), predicted[i].cpu()))

    # 可视化正确预测
    print("正确预测的样本:")
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for idx, (img, true_label, pred_label) in enumerate(correct_samples[:20]):
        ax = axes[idx // 5, idx % 5]
        ax.imshow(img.squeeze(), cmap='gray')
        ax.set_title(f"True: {true_label}, Pred: {pred_label}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()

    # 可视化错误预测
    print("错误预测的样本:")
    fig, axes = plt.subplots(4, 5, figsize=(15, 12))
    for idx, (img, true_label, pred_label) in enumerate(incorrect_samples[:20]):
        ax = axes[idx // 5, idx % 5]
        ax.imshow(img.squeeze(), cmap='gray')
        ax.set_title(f"True: {true_label}, Pred: {pred_label}", color='red')
        ax.axis('off')
    plt.tight_layout()
    plt.show()


def print_classification_report(preds, targets):
    """
    打印分类报告
    包含精确率、召回率、F1分数等指标
    """
    report = classification_report(targets, preds, digits=4)
    print("分类报告:")
    print(report)
    return report


def test_model_performance():
    """
    完整测试流程
    """
    # 加载数据
    _, _, test_loader, _ = load_mnist_data(batch_size=64)

    # 加载模型
    model = SimpleCNN()
    trainer = Trainer(model)

    # 加载训练好的权重
    try:
        trainer.load_model('models/simple_cnn.pth')
    except:
        print("未找到训练好的模型，请先运行训练...")
        return

    # 评估模型
    print("评估模型性能...")
    preds, targets, probs, accuracy = evaluate_model(model, test_loader)

    # 打印分类报告
    print_classification_report(preds, targets)

    # 绘制混淆矩阵
    plot_confusion_matrix(preds, targets)

    # 可视化预测结果
    visualize_predictions(model, test_loader)

    # 检查是否达到90%准确率
    if accuracy > 90:
        print(f"\n🎉 恭喜！模型准确率达到 {accuracy:.2f}%，超过90%的目标！")
    else:
        print(f"\n⚠️ 模型准确率为 {accuracy:.2f}%，未达到90%的目标。")
        print("可以尝试：")
        print("1. 增加训练轮数")
        print("2. 使用改进的CNN模型")
        print("3. 调整超参数（学习率、批大小等）")

    return accuracy


if __name__ == "__main__":
    test_model_performance()