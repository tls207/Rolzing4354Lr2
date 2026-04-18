from PIL import Image
import numpy as np
import struct

# имя входного файла
input_file = "rgb.png"

img = Image.open(input_file).convert("RGB")
rgb = np.array(img)


def rgb_to_ycbcr(rgb):
    R = rgb[..., 0].astype(np.float32)
    G = rgb[..., 1].astype(np.float32)
    B = rgb[..., 2].astype(np.float32)

    Y  = 0.299 * R + 0.587 * G + 0.114 * B
    Cb = 128 - 0.168736 * R - 0.331264 * G + 0.5 * B
    Cr = 128 + 0.5 * R - 0.418688 * G - 0.081312 * B

    ycbcr = np.stack([Y, Cb, Cr], axis=-1)
    return np.clip(ycbcr, 0, 255).astype(np.uint8)


def ycbcr_to_rgb(ycbcr):
    Y  = ycbcr[..., 0].astype(np.float32)
    Cb = ycbcr[..., 1].astype(np.float32)
    Cr = ycbcr[..., 2].astype(np.float32)

    R = Y + 1.402 * (Cr - 128)
    G = Y - 0.344136 * (Cb - 128) - 0.714136 * (Cr - 128)
    B = Y + 1.772 * (Cb - 128)

    rgb = np.stack([R, G, B], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


ycbcr = rgb_to_ycbcr(rgb)
rgb_back = ycbcr_to_rgb(ycbcr)


Image.fromarray(ycbcr).save("ycbcr_" + input_file)
Image.fromarray(rgb_back).save(input_file.replace(".png", "2.png"))

diff = np.abs(rgb.astype(int) - rgb_back.astype(int))
print("Максимальная ошибка:", diff.max())


def detect_colorspace_code(array):
    if array.ndim == 3 and array.shape[2] == 3:
        return 0  # rgb
    elif array.ndim == 2 or array.shape[2] == 1:
        return 1  # gray
    else:
        return 255

def detect_color_model_code(model):
    model = model.lower()
    if model == "rgb":
        return 0
    elif model == "ycbcr":
        return 1
    else:
        return 255

def save_raw(filename, array, color_model):
    h, w, c = array.shape

    colorspace_code = detect_colorspace_code(array)
    color_model_code = detect_color_model_code(color_model)

  
    header = struct.pack(
        "<IIBBB",
        w,
        h,
        colorspace_code,
        color_model_code,
        0  
    )

    with open(filename, "wb") as f:
        f.write(header)
        f.write(array.tobytes())

save_raw("ycbcr.raw", ycbcr, "ycbcr")
save_raw("rgb2.raw", rgb_back, "rgb")
