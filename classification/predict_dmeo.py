import argparse
from tkinter import Image

from loguru import logger
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import matplotlib

import cv2
matplotlib.use('TkAgg')
from PIL import Image
from Classification import Classification
from utils.transform import build_transforms
def put_text_inside(img, text, org, font_scale, color, thickness, font=cv2.FONT_HERSHEY_SIMPLEX):
    """
    在图像上绘制文本，并自动调整坐标确保文本完全可见。
    参数：
        img: 图像数组
        text: 要绘制的字符串
        org: 原始左下角坐标 (x, y)
        font_scale: 字体大小
        color: 颜色 (B,G,R)
        thickness: 线条粗细
        font: 字体类型
    返回：
        实际使用的坐标 (x, y)
    """
    h, w = img.shape[:2]
    # 获取文本尺寸
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    # th 是整个文本的高度（包括上升和下降部分），baseline 是基线到文本底部的距离

    x, y = org

    # 调整 x 方向
    if x + tw > w:
        x = max(0, w - tw - 5)   # 向右溢出时，向左移动，留5像素边距
    if x < 0:
        x = 5                    # 向左溢出时，向右移动

    # 调整 y 方向（文本左下角坐标）
    # 文本实际占据像素行范围 [y - th, y]，需确保：
    #   y - th >= 0 （顶部不溢出）
    #   y <= h      （底部不溢出）
    if y - th < 0:
        y = th + 5               # 向上溢出时，向下移动，留5像素边距
    if y > h:
        y = h - 5                # 向下溢出时，向上移动

    cv2.putText(img, text, (x, y), font, font_scale, color, thickness)
    return x, y




if __name__ == '__main__':
    parse = argparse.ArgumentParser("classification detect")
    parse.add_argument('--weights', type=str, required=True, help='weight path')
    parse.add_argument('--model_name', type=str, default='resnet50', help='backbone name')
    parse.add_argument('--classes_path', type=str, default='cls_classes.txt')
    parse.add_argument('--cuda', action='store_false', default='use cuda')
    parse.add_argument('--input_shape', type=list, default=[224, 224], help='input shape')
    parse.add_argument('--img_path', type=str, required=True, help='img path')
    parse.add_argument('--visualize', action='store_true', default=False, help='feature visualize')
    opt = parse.parse_args()
    logger.info(opt)
    if opt.visualize:
        os.makedirs('feat/', exist_ok=True)
    classification = Classification(opt.classes_path, opt.model_name, opt.input_shape, opt.weights, opt.cuda)
    img_pil = Image.open(opt.img_path).convert('RGB')
    iw, ih = img_pil.size
    h, w = opt.input_shape
    scale = min(w/iw, h/ih)
    nw = int(iw * scale)
    nh = int(ih * scale)
    dx = (w - nw) // 2
    dy = (h - nh) // 2
    new_image = Image.new('RGB',(w, h), (128,128,128))
    new_image.paste(img_pil, (dx,dy))
    new_image = build_transforms(opt,False)(new_image).unsqueeze(0)
    res = classification.detect_image(new_image, opt.visualize)
    text = 'Class:%s Probability:%.2f%%' % (res[0], res[1]*100)
    axis = (15, 30)
    # font set
    font = cv2.FONT_HERSHEY_SIMPLEX
    fontScale = 1
    color = (0, 255, 0)
    thickness = 2
    print(text)



