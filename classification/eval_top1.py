import cv2
import numpy as np
import torch
from PIL import Image
from Classification import Classification
import argparse
from torchvision import transforms as T

class top1_Classification(Classification):
    def __init__(self, classes_path, model_name, input_shape, model_path, cuda):
        super().__init__(classes_path, model_name, input_shape, model_path, cuda)
        self.input_shape = input_shape
        # 定义与训练验证集完全相同的 transform
        self.transform = T.Compose([
            T.Resize(input_shape),                     # 注意：Resize 接受 (H, W)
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
        # 应用 transform
        img_tensor = self.transform(new_image).unsqueeze(0)  # [1,3,H,W]
        if self.cuda:
            img_tensor = img_tensor.cuda()
        with torch.no_grad():
            outputs = self.model(img_tensor)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            preds = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        return np.argmax(preds)

def evaluteTop1(classfication, lines):
    correct = 0
    total = len(lines)
    for index, line in enumerate(lines):
        annotation_path = line.split(';')[1].split()[0]
        x = cv2.imread(annotation_path)
        y = int(line.split(';')[0])

        pred = classfication.detect_image(x)
        correct += pred == y
        if index % 100 == 0:
            print("[%d/%d]"%(index, total))
    return correct / total


if __name__ == '__main__':
    parse = argparse.ArgumentParser("eval top1")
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
    classfication = top1_Classification(classes_path, model_name, input_shape, model_path, cuda)
    with open("./cls_test.txt", "r") as f:
        lines = f.readlines()
    top1 = evaluteTop1(classfication, lines)
    print("top-1 accuracy = %.2f%%" % (top1*100))