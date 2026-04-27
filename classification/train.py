import argparse
import time
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from nets import get_model_from_name
from utils.dataloader import CustomDataset
from utils.utils import get_classes, weights_init
from utils.transform import build_transforms
from utils.utils_fit import fit_one_epoch


if __name__ == '__main__':
    parse = argparse.ArgumentParser("classification train")
    parse.add_argument('--cuda', action='store_false', help='use cuda')
    parse.add_argument('--classes_path', type=str, default='cls_classes.txt', help='classes txt path')
    parse.add_argument('--input_shape', type=list, default=[224, 224], help='input shape')
    parse.add_argument('--backbone', type=str, default='resnet50', help='backbone name,mobilenet,resnet50,vgg16,vit,alexnet')
    parse.add_argument('--model_path', type=str, default='model_data/resnet50-19c8e357.pth', help='model path')
    parse.add_argument('--Freeze', action='store_true', help='freeze train')
    parse.add_argument('--anntation_path', type=str, default='cls_train.txt')
    parse.add_argument('--test_anntation_path', type=str, default='cls_test.txt')
    parse.add_argument('--num_workers', type=int, default=4, help='number of workers')
    parse.add_argument('--init_epoch', type=int, default=0, help='init epoch')
    parse.add_argument('--Freeze_epoch', type=int, default=0, help='freeze train epoch')
    parse.add_argument('--epoch', type=int, default=30, help='total train epoch')
    parse.add_argument('--lr', default=1e-3, help='lr')
    parse.add_argument('--batch_size', type=int, default=32)
    args = parse.parse_args()
    print(args)

    # 验证集的划分
    val_split = 0.1
    class_names, num_classes = get_classes(args.classes_path)
    print(f"\nnum_classes:{num_classes}")
    backbone = args.backbone
    if backbone != 'vit':
        model = get_model_from_name[backbone](num_classes=num_classes, pretrained=False)
    else:
        model = get_model_from_name[backbone](input_shape=args.input_shape, num_classes=num_classes, pretrained=False)

    model_path = args.model_path
    device_ids = [x for x in range(torch.cuda.device_count())]
    print("device_ids: ", device_ids)
    device = torch.device('cuda:' + str(device_ids[0]) if args.cuda else 'cpu')
    if model_path == "":
        weights_init(model)
    else:
        # 加载预权重
        print("Loading weights into state dict...")
        pretrained_dict = torch.load(model_path)
        model_dict = model.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if pretrained_dict[k].shape == model_dict[k].shape}
        print(model.load_state_dict(pretrained_dict, strict=False))

    model_train = model.train()
    if args.cuda:
        if torch.cuda.device_count() > 1:
            model_train = torch.nn.DataParallel(model_train, device_ids=device_ids)
        model_train = model_train.to(device)
    annotation_path = args.anntation_path
    test_anntation_path = args.test_anntation_path
    with open(annotation_path, 'r',encoding='utf-8') as f:
        lines = f.readlines()
    with open(test_anntation_path,'r',encoding='utf-8') as f:
        test_line = f.readlines()
    np.random.seed(10101)
    np.random.shuffle(lines)
    num_val = len(test_line)
    num_train = len(lines)
    Batch_size = args.batch_size
    epoch_step = num_train // Batch_size
    epoch_step_val = num_val // Batch_size
    print("number of train datasets: ", num_train)
    print("number of val datasets: ", num_val)
    if epoch_step == 0 or epoch_step_val == 0:
        raise ValueError("数据集过小，无法进行训练，请扩充数据集。")
    optimizer = optim.Adam(model_train.parameters(), args.lr, weight_decay=5e-4)
    lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.94)

    input_shape = args.input_shape
    num_workers = args.num_workers
    train_dataset = CustomDataset(lines[:num_train], input_shape, transform=build_transforms(args, True))
    val_dataset = CustomDataset(test_line[:num_val], input_shape, transform=build_transforms(args, False))
    gen = DataLoader(train_dataset, batch_size=Batch_size, num_workers=num_workers, pin_memory=True,
                     drop_last=True, shuffle=True)
    gen_val = DataLoader(val_dataset, batch_size=Batch_size, num_workers=num_workers, pin_memory=True,
                         drop_last=True, shuffle=False)
    init_epoch = args.init_epoch
    if args.Freeze:
        Freeze_epoch = args.Freeze_epoch
        print("\nstart freeze train\n")
        model.freeze_backbone()
        t1 = time.time()
        # 0~Freeze_epoch是冻结训练
        for epoch in range(init_epoch, Freeze_epoch):
            fit_one_epoch(model_train, model, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, Freeze_epoch, args.cuda,class_names)

        print("\nstart unfreeze train\n")
        lr = args.lr * 0.1
        optimizer = optim.Adam(model_train.parameters(), lr, weight_decay=5e-4)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.94)
        model.Unfreeze_backbone()
        # 解冻训练
        for epoch in range(Freeze_epoch, args.epoch):
            fit_one_epoch(model_train, model, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, args.epoch, args.cuda,class_names)
            lr_scheduler.step()
        t2 = time.time()
        diff = t2 - t1
        hours = int(diff // 3600)
        minutes = int((diff % 3600) // 60)
        seconds = int(diff % 60)
        print(f"train done . {hours}小时{minutes}分钟{seconds}秒")
    else:  # 解冻训练
        lr = args.lr * 0.1
        optimizer = optim.Adam(model_train.parameters(), lr, weight_decay=5e-4)
        lr_scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.94)
        model.Unfreeze_backbone()
        t1 = time.time()
        for epoch in range(init_epoch, args.epoch):
            fit_one_epoch(model_train, model, optimizer, epoch, epoch_step, epoch_step_val, gen, gen_val, args.epoch,
                          args.cuda,class_names)
            lr_scheduler.step()
        t2 = time.time()
        diff = t2 - t1
        hours = int(diff // 3600)
        minutes = int((diff % 3600) // 60)
        seconds = int(diff % 60)
        print(f"train done . {hours}小时{minutes}分钟{seconds}秒")
