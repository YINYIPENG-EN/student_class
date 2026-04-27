import argparse

import numpy as np
import torch
from PIL import Image

from Classification import Classification
import cv2
from torchvision import transforms as T


class top5_Classification(Classification):
    def __init__(self, classes_path, model_name, input_shape, model_path, cuda):
        super(top5_Classification, self).__init__(classes_path=classes_path,
                                                  model_name=model_name,
                                                  input_shape=input_shape,
                                                  model_path=model_path,
                                                  cuda=cuda)
        self.input_shape = input_shape

        self.transform = T.Compose([
            T.Resize(input_shape),  # 注意：Resize 接受 (H, W)
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    def detect_image(self, image):
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(image_rgb)
        iw, ih = pil_img.size
        h, w = self.input_shape  # 目标尺寸
        scale = min(w / iw, h / ih)
        nw = int(iw * scale)
        nh = int(ih * scale)
        dx = (w - nw) // 2
        dy = (h - nh) // 2
        pil_img = pil_img.resize((nw, nh), Image.BICUBIC)
        new_image = Image.new('RGB', (w, h), (128, 128, 128))
        new_image.paste(pil_img, (dx, dy))
        with torch.no_grad():
            photo = self.transform(new_image).unsqueeze(0)  # [1,3,H,W]
            if self.cuda:
                photo = photo.cuda()
            preds   = torch.softmax(self.model(photo)[0], dim=-1).cpu().numpy()

        arg_pred = np.argsort(preds)[::-1] # argsort是从小到大排序，返回索引值，[::-1]从大到小
        arg_pred_top5 = arg_pred[:5]  # 取前5个
        return arg_pred_top5

def evaluteTop5(classfication, lines):
    correct = 0
    total = len(lines)
    for index, line in enumerate(lines):
        annotation_path = line.split(';')[1].split()[0]
        x = cv2.imread(annotation_path)
        y = int(line.split(';')[0])

        pred = classfication.detect_image(x)
        correct += y in pred
        if index % 100 == 0:
            print("[%d/%d]"%(index, total))
    return correct / total

if __name__ == '__main__':
    parse = argparse.ArgumentParser("eval top5")
    parse.add_argument('--cls_txt', type=str, default='cls_classes.txt')
    parse.add_argument('--model_name', type=str, default='resnet50')
    parse.add_argument('--input_shape', type=list, default=[224,224])
    parse.add_argument('--weights', type=str, required=True, help='weight path')
    parse.add_argument('--cuda', action='store_false')
    opt = parse.parse_args()
    print(opt)

    classes_path = opt.cls_txt
    model_name = opt.model_name
    input_shape = opt.input_shape
    model_path = opt.weights
    cuda = opt.cuda
    classfication = top5_Classification(classes_path, model_name, input_shape, model_path, cuda)
    with open("./cls_test.txt","r") as f:
        lines = f.readlines()
    top5 = evaluteTop5(classfication, lines)
    print("top-5 accuracy = %.2f%%" % (top5*100))
