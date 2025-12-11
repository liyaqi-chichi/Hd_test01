"""
主训练脚本
运行此脚本来训练和评估模型
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import load_mnist_data, visualize_samples
from src.model import SimpleCNN, ImprovedCNN, test_model
from src.train import Trainer, train_simple_model
from src.evaluate import evaluate_model, plot_confusion_matrix, visualize_predictions, print_classification_report


def main():
    """主函数"""
    print("=" * 60)
    print("MNIST手写数字分类项目")
    print("=" * 60)

    # 步骤1: 加载和可视化数据
    print("\n1. 加载MNIST数据集...")
    train_loader, val_loader, test_loader, input_shape = load_mnist_data(batch_size=64)

    print("\n2. 可视化训练样本...")
    visualize_samples(train_loader, num_samples=10)

    # 步骤2: 测试模型结构
    print("\n3. 测试模型结构...")
    model = test_model()

    # 步骤3: 训练模型
    print("\n4. 开始训练模型...")
    trainer = Trainer(model)
    trainer.train(train_loader, val_loader, epochs=10, save_path='models/simple_cnn.pth')

    # 绘制训练历史
    trainer.plot_training_history()

    # 步骤4: 评估模型
    print("\n5. 评估模型性能...")
    preds, targets, probs, accuracy = evaluate_model(model, test_loader)

    # 打印分类报告
    print_classification_report(preds, targets)

    # 绘制混淆矩阵
    plot_confusion_matrix(preds, targets)

    # 可视化预测结果
    visualize_predictions(model, test_loader)

    # 结果判断
    if accuracy > 90:
        print(f"\n{'=' * 60}")
        print(f"✅ 成功！测试集准确率: {accuracy:.2f}% > 90%")
        print(f"{'=' * 60}")
    else:
        print(f"\n{'=' * 60}")
        print(f"⚠️ 未达标！测试集准确率: {accuracy:.2f}% < 90%")
        print("建议尝试改进的CNN模型或增加训练轮数")
        print(f"{'=' * 60}")

    return accuracy


def train_improved_model():
    """训练改进的模型"""
    print("\n训练改进的CNN模型...")

    # 加载数据
    train_loader, val_loader, test_loader, _ = load_mnist_data(batch_size=64)

    # 创建改进的模型
    model = ImprovedCNN()

    # 训练
    trainer = Trainer(model)
    trainer.train(train_loader, val_loader, epochs=15, save_path='models/improved_cnn.pth')

    # 评估
    preds, targets, probs, accuracy = evaluate_model(model, test_loader)

    if accuracy > 90:
        print(f"\n🎉 改进模型准确率: {accuracy:.2f}%，超过90%！")

    return accuracy


if __name__ == "__main__":
    # 确保models目录存在
    os.makedirs('models', exist_ok=True)
    os.makedirs('data', exist_ok=True)

    # 训练简单模型
    accuracy = main()

    # 如果简单模型不达标，尝试改进模型
    if accuracy <= 90:
        print("\n简单模型未达标，尝试改进模型...")
        train_improved_model()