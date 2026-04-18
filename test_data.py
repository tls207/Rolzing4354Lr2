from PIL import Image
import struct
import os

# Загрузка исходных изображений
rgb_file = "rgb.png"
rgb_img = Image.open(rgb_file)

lenna_file = "Lenna.png"
lenna_img = Image.open(lenna_file)

#  Конвертации для rgb.png
gray = rgb_img.convert("L")
bw = gray.point(lambda c: round(c / 255) * 255)
bw_dither = gray.convert(mode="1")
bw = bw.convert(mode="1")

# PNG версии
gray.save("rgb_gray.png")
bw.save("rgb_bw.png")
bw_dither.save("rgb_bw_dither.png")


# Определение цветового пространства

def detect_colorspace_code(image):
    mode = image.mode
    if mode == "RGB":
        return 0
    elif mode == "L":
        return 1
    elif mode == "1":
        return 2
    else:
        return 255  # неизвестный тип



# Функция сохранения RAW

def save_raw(filename, image):
    width, height = image.size
    data = image.tobytes()

    colorspace_code = detect_colorspace_code(image)

   
    header = struct.pack(
        "<IIBB",   
        width,
        height,
        colorspace_code,
        0          
    )

    with open(filename, "wb") as f:
        f.write(header)
        f.write(data)



#  Сохраняем RAW файлы

save_raw("rgb.raw", rgb_img)
save_raw("rgb_gray.raw", gray)
save_raw("rgb_bw.raw", bw)
save_raw("rgb_bw_dither.raw", bw_dither)
save_raw("lenna.raw", lenna_img)


# 7. Сравнение размеров
def compare_sizes(original_file, raw_file):
    if not os.path.exists(original_file) or not os.path.exists(raw_file):
        print(f"{original_file} или {raw_file} не найден!")
        return
    size_orig = os.path.getsize(original_file)
    size_raw = os.path.getsize(raw_file)
    print(f"{original_file}: {size_orig} байт")
    print(f"{raw_file}: {size_raw} байт")
    print(f"Примерный коэффициент сжатия: {size_orig / size_raw:.2f}")


compare_sizes(rgb_file, "rgb.raw")
compare_sizes("rgb_gray.png", "rgb_gray.raw")
compare_sizes("rgb_bw.png", "rgb_bw.raw")
compare_sizes("rgb_bw_dither.png", "rgb_bw_dither.raw")
compare_sizes(lenna_file, "lenna.raw")
