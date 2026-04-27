import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import  DataLoader
from utils.dataloader import CustomDataset
from utils.transform import build_transforms
from tqdm import tqdm
from sklearn.metrics import precision_recall_fscore_support, classification_report, f1_score

from nets import get_model_from_name
from utils.utils import get_classes

def find_best_threshold(probs, labels, positive_class_idx=1, thresholds=None):
    """
    寻找使正类 F1 最大化的阈值
    probs: 正类的概率 (N,)
    labels: 真实标签 (N,)
    positive_class_idx: 正类的索引，默认1
    thresholds: 候选阈值列表，默认 np.arange(0.1, 0.95, 0.05)
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 0.95, 0.05)
    best_thresh = 0.5
    best_f1 = 0.0
    best_metrics = None
    for thresh in thresholds:
        preds = (probs > thresh).astype(int)
        # 只计算正类的 F1
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, preds, labels=[positive_class_idx], average=None
        )
        f1_pos = f1[0]
        if f1_pos > best_f1:
            best_f1 = f1_pos
            best_thresh = thresh
            best_metrics = (precision[0], recall[0], f1_pos)
    return best_thresh, best_f1, best_metrics

def main():
    parser = argparse.ArgumentParser(description='Find optimal threshold for binary classification')
    parser.add_argument('--weights', type=str, required=True, help='path to model weights')
    parser.add_argument('--model_name', type=str, default='resnet50', help='backbone name')
    parser.add_argument('--classes_path', type=str, default='cls_classes.txt', help='path to class names file')
    parser.add_argument('--input_shape', type=int, nargs=2, default=[224, 224], help='input height and width')
    parser.add_argument('--test_annotation_path', type=str, default='cls_test.txt', help='path to test annotation file')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for inference')
    parser.add_argument('--num_workers', type=int, default=4, help='number of data loading workers')
    parser.add_argument('--cuda', action='store_false', help='use CUDA')
    parser.add_argument('--positive_class', type=str, default='play_phone', help='name of the positive class (used to determine its index)')
    parser.add_argument('--threshold_step', type=float, default=0.5, help='step size for threshold sweep')
    parser.add_argument('--plot', action='store_true', help='plot F1 vs threshold curve')
    opt = parser.parse_args()

    print(opt)

    # 读取类别
    class_names, num_classes = get_classes(opt.classes_path)
    assert num_classes == 2, f"This script is designed for binary classification, but got {num_classes} classes."
    print(f'Classes: {class_names}')

    # 确定正类的索引
    if opt.positive_class not in class_names:
        raise ValueError(f"Positive class '{opt.positive_class}' not found in {class_names}")
    pos_idx = class_names.index(opt.positive_class)
    neg_idx = 1 - pos_idx
    print(f"Positive class: {class_names[pos_idx]} (index {pos_idx})")


    # 数据集和数据加载器
    with open(opt.test_annotation_path,'r',encoding='utf-8') as f:
        test_line = f.readlines()
    f.close()
    num_val = len(test_line)
    test_dataset = CustomDataset(test_line[:num_val], opt.input_shape, transform=build_transforms(opt, False))
    test_loader = DataLoader(test_dataset, batch_size=opt.batch_size,
                             shuffle=False, num_workers=opt.num_workers,
                             pin_memory=True)

    # 加载模型
    device = torch.device('cuda' if opt.cuda and torch.cuda.is_available() else 'cpu')
    if opt.model_name != "vit":
        model = get_model_from_name[opt.model_name](num_classes=num_classes, pretrained=False)
    else:
        model = get_model_from_name[opt.model_name](input_shape=opt.input_shape, num_classes=num_classes, pretrained=False)

    state_dict = torch.load(opt.weights, map_location='cpu')
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()

    # 收集正类概率和真实标签
    all_probs = []   # 正类的概率
    all_labels = []  # 真实标签（0或1）
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images = images.to(device)
            outputs = model(images)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            # 计算 softmax 概率
            probs = torch.softmax(outputs, dim=1)  # (batch, num_classes)
            prob_pos = probs[:, pos_idx].cpu().numpy()  # 正类概率
            all_probs.extend(prob_pos)
            all_labels.extend(labels.numpy())

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # 定义阈值搜索范围
    thresholds = np.arange(0.1, 0.95, opt.threshold_step)
    # 寻找最佳阈值（基于正类F1）
    best_thresh, best_f1, (best_prec, best_rec, _) = find_best_threshold(
        all_probs, all_labels, positive_class_idx=pos_idx, thresholds=thresholds
    )

    print("\n" + "="*50)
    print(f"Optimal threshold for class '{class_names[pos_idx]}': {best_thresh:.4f}")
    print(f"At this threshold: Precision={best_prec:.4f}, Recall={best_rec:.4f}, F1={best_f1:.4f}")
    print("="*50)

    # 使用最佳阈值重新计算全部指标
    preds_opt = (all_probs > best_thresh).astype(int)
    # 每个类别指标
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, preds_opt, labels=range(num_classes), average=None
    )
    print("\nPer-class metrics (using optimal threshold):")
    for i, name in enumerate(class_names):
        print(f"{name:15s} Precision: {precision[i]:.4f}, Recall: {recall[i]:.4f}, F1: {f1[i]:.4f}, Support: {support[i]}")

    # 宏观/加权平均
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, preds_opt, labels=range(num_classes), average='macro'
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, preds_opt, labels=range(num_classes), average='weighted'
    )
    print("\nAverages:")
    print(f"Macro Avg     Precision: {p_macro:.4f}, Recall: {r_macro:.4f}, F1: {f1_macro:.4f}")
    print(f"Weighted Avg  Precision: {p_weighted:.4f}, Recall: {r_weighted:.4f}, F1: {f1_weighted:.4f}")

    # 默认阈值 0.5 下的指标作为对比
    preds_default = (all_probs > 0.5).astype(int)
    f1_default = f1_score(all_labels, preds_default, average='binary' if num_classes==2 else 'macro')
    print(f"\nDefault threshold (0.5) F1 (positive class): {f1_default:.4f}")
    print(f"Improvement: {best_f1 - f1_default:.4f}")

    # 可选：绘制曲线
    if opt.plot:
        f1_scores = []
        for thresh in thresholds:
            preds = (all_probs > thresh).astype(int)
            _, _, f1_tmp, _ = precision_recall_fscore_support(
                all_labels, preds, labels=[pos_idx], average=None
            )
            f1_scores.append(f1_tmp[0])
        plt.figure(figsize=(8,5))
        plt.plot(thresholds, f1_scores, marker='o')
        plt.axvline(best_thresh, color='r', linestyle='--', label=f'Best threshold = {best_thresh:.3f}')
        plt.xlabel('Threshold')
        plt.ylabel('F1 Score (positive class)')
        plt.title('F1 vs Threshold')
        plt.legend()
        plt.grid(True)
        plt.savefig('threshold_f1_curve.png')
        plt.show()
        print("Threshold-F1 curve saved as 'threshold_f1_curve.png'")

    # 可选：保存最佳阈值到文件
    with open('best_threshold.txt', 'w') as f:
        f.write(f"{best_thresh:.6f}\n")
    print("Best threshold saved to 'best_threshold.txt'")

if __name__ == '__main__':
    main()