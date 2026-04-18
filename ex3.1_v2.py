from PIL import Image
import numpy as np


def downsample(img, factor):
  
    return img[::factor, ::factor]



def upsample(img, factor):
    return img.repeat(factor, axis=0).repeat(factor, axis=1)



input_file = "rgb.png"
K = 4   
img = Image.open(input_file).convert("RGB")
rgb = np.array(img)

rgb_small = downsample(rgb, K)
Image.fromarray(rgb_small.astype(np.uint8)).save(f"downsampled_{K}x_" + input_file)

rgb_big = upsample(rgb_small, K)
Image.fromarray(rgb_big.astype(np.uint8)).save(f"upsampled_{K}x_" + input_file)


h, w = rgb_big.shape[:2]
rgb_cropped = rgb[:h, :w]

diff = np.abs(rgb_cropped.astype(int) - rgb_big.astype(int))

print("Коэффициент:", K)
print("Максимальная ошибка после down up:", diff.max())
print("Средняя ошибка:", diff.mean())
