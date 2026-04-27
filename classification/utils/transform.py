from torchvision import transforms as T

def build_transforms(cfg, is_train=True):
    if is_train:
        transform = T.Compose([
            T.Resize(cfg.input_shape),
            T.RandomHorizontalFlip(),
            T.RandomRotation(30),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    else:
        transform = T.Compose([
            T.Resize(cfg.input_shape),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    return transform
    # 训练：随机缩放裁剪（保持比例）+ 随机翻转/旋转
    # if is_train:
    #     transform = T.Compose([
    #         T.RandomResizedCrop(size=cfg.input_shape, scale=(0.8, 1.0)),
    #         T.RandomHorizontalFlip(),
    #         T.RandomRotation(30),
    #         T.ToTensor(),
    #         T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #     ])
    # else:
    #     transform = T.Compose([
    #         T.Resize(int(cfg.input_shape[0] / 0.875)),  # 例如 224/0.875 ≈ 256
    #         T.CenterCrop(cfg.input_shape),
    #         T.ToTensor(),
    #         T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    #     ])
    # return transform
