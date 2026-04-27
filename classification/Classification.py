import torch
import torch.nn as nn
import torchvision.transforms as T
import numpy as np

from nets import get_model_from_name
from tools.features_vision import CNN_Feature_Visualization
from utils.utils import get_classes


class Classification(object):
    def __init__(self, classes_path, model_name, input_shape, model_path, cuda):
        self.classes_path = classes_path
        self.backbone = model_name
        self.input_shape = input_shape
        self.model_path = model_path
        self.cuda = cuda
        self.class_names, self.num_classes = get_classes(self.classes_path)
        self.generate()
        self.transform = T.Compose([
            T.Resize(input_shape),  # 注意：Resize 接受 (H, W)
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    def generate(self):
        if self.backbone != "vit":
            self.model  = get_model_from_name[self.backbone](num_classes = self.num_classes, pretrained = False)
        else:
            self.model  = get_model_from_name[self.backbone](input_shape = self.input_shape, num_classes = self.num_classes, pretrained = False)
        device  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.load_state_dict(torch.load(self.model_path, map_location=device))
        self.model = self.model.eval()
        print('{} model, and classes loaded.'.format(self.model_path))
        if self.cuda:
            self.model = nn.DataParallel(self.model)
            self.model = self.model.cuda()

    def detect_image(self, image, visualize=False):
        photo = image
        with torch.no_grad():
            if self.cuda:
                photo = photo.cuda()
            preds = torch.softmax(self.model(photo)[0], dim=-1).cpu().numpy() # model(photo).shape = （batch_size,num_classes）
            if visualize:
                if isinstance(self.model, torch.nn.DataParallel):
                    self.model = self.model.module
                if self.backbone in ['mobilenet', 'vgg16']:
                    for name, m in self.model.features.named_children():
                        try:
                            photo = m(photo)
                            b, c, h, w = photo.shape
                            if h > 1 and w > 1:
                                CNN_Feature_Visualization(photo, name)
                        except:
                            continue
                else:  # resnet
                    for name, m in self.model.named_children():
                        try:
                            photo = m(photo)
                            b, c, h, w = photo.shape
                            if h > 1 and w > 1:
                                CNN_Feature_Visualization(photo, name)
                        except:
                            continue
        #   获得所属种类
        class_name = self.class_names[np.argmax(preds)]  # np.argmax(preds)获得preds中概率最大的索引
        probability = np.max(preds)  # 获得概率值
        return class_name, probability