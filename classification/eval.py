import argparse
import torch
import numpy as np
from torch.utils.data import DataLoader
from utils.dataloader import CustomDataset
from utils.transform import build_transforms
from sklearn.metrics import precision_recall_fscore_support, classification_report
from nets import get_model_from_name
from utils.utils import get_classes
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description='Evaluate classification model: Precision, Recall, F1')
    parser.add_argument('--weights', type=str, required=True, help='path to model weights')
    parser.add_argument('--model_name', type=str, default='resnet50', help='backbone name')
    parser.add_argument('--classes_path', type=str, default='cls_classes.txt', help='path to class names file')
    parser.add_argument('--input_shape', type=int, nargs=2, default=[224, 224], help='input height and width')
    parser.add_argument('--test_annotation', type=str, default='cls_test.txt', help='path to test annotation file')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size for inference')
    parser.add_argument('--num_workers', type=int, default=4, help='number of data loading workers')
    parser.add_argument('--cuda', action='store_true', help='use CUDA')
    opt = parser.parse_args()

    print(opt)

    # 读取类别
    class_names, num_classes = get_classes(opt.classes_path)
    print(f'Classes: {class_names}')
    with open(opt.test_annotation,'r',encoding='utf-8') as f:
        test_line = f.readlines()
    # 创建数据集和数据加载器
    test_dataset = CustomDataset(test_line, opt.input_shape,build_transforms(opt,False))
    test_loader = DataLoader(test_dataset, batch_size=opt.batch_size,
                             shuffle=False, num_workers=opt.num_workers,
                             pin_memory=True)

    # 加载模型
    device = torch.device('cuda' if opt.cuda and torch.cuda.is_available() else 'cpu')
    if opt.model_name != "vit":
        model = get_model_from_name[opt.model_name](num_classes=num_classes, pretrained=False)
    else:
        model = get_model_from_name[opt.model_name](input_shape=opt.input_shape, num_classes=num_classes, pretrained=False)

    # 加载权重
    state_dict = torch.load(opt.weights, map_location='cpu')
    # 处理 DataParallel 保存的权重（键名可能带有 'module.'）
    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k  # 去掉 'module.' 前缀
        new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=True)
    model = model.to(device)
    model.eval()

    # 推理并收集预测和真实标签
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images = images.to(device)
            outputs = model(images)
            # 处理可能的 tuple 输出
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)

    # 计算每个类别的 Precision, Recall, F1
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, labels=range(num_classes), average=None
    )

    # 打印每个类别的指标
    print("\nPer-class metrics:")
    for i, name in enumerate(class_names):
        print(f"{name:15s} Precision: {precision[i]:.4f}, Recall: {recall[i]:.4f}, F1: {f1[i]:.4f}, Support: {support[i]}")

    # 宏观平均
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=range(num_classes), average='macro'
    )
    # 加权平均
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_labels, all_preds, labels=range(num_classes), average='weighted'
    )

    print("\nAverages:")
    print(f"Macro Avg     Precision: {p_macro:.4f}, Recall: {r_macro:.4f}, F1: {f1_macro:.4f}")
    print(f"Weighted Avg  Precision: {p_weighted:.4f}, Recall: {r_weighted:.4f}, F1: {f1_weighted:.4f}")

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, digits=4))

if __name__ == '__main__':
    main()