import torchvision.transforms as T
from PIL import Image
transform = T.Compose([
            T.Resize([384, 128]), # T.Rezie(H,W)
    T.ToTensor()
        ])

img = Image.open('../datasets/train/play_phone/0aK6bgjmLEPMxs4rDtlVHIqfkTpJUW7v.jpg').convert('RGB')  # Image中，size(W,H)
iw, ih = img.size
h, w = [384, 128]  # 目标尺寸
scale = min(w / iw, h / ih)
nw = int(iw * scale)
nh = int(ih * scale)
dx = (w - nw) // 2
dy = (h - nh) // 2
image = img.resize((nw, nh), Image.BICUBIC)
new_image = Image.new('RGB', (w, h), (128, 128, 128))
new_image.paste(image, (dx, dy))
print(new_image.size)
img = transform(img)
print(img.shape)

