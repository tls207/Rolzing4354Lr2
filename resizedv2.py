from PIL import Image
import numpy as np

def resize_bilinear_numpy(img, new_h, new_w):
    h, w = img.shape[:2]
    channels = 1 if img.ndim == 2 else img.shape[2]

    # Сетка координат нового изображения
    y = np.linspace(0, h - 1, new_h)
    x = np.linspace(0, w - 1, new_w)
    x_grid, y_grid = np.meshgrid(x, y)

    # Нижние индексы
    x0 = np.floor(x_grid).astype(int)
    y0 = np.floor(y_grid).astype(int)

    # Верхние индексы
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)

    # Весовые коэффициенты
    wx = x_grid - x0
    wy = y_grid - y0

    # Делаем wx, wy трёхканальными, если RGB
    if channels > 1:
        wx = wx[..., None]
        wy = wy[..., None]

    # Если grayscale добавляем канал
    if channels == 1:
        img = img[:, :, None]

    # Четыре соседних пикселя
    Ia = img[y0, x0]
    Ib = img[y0, x1]
    Ic = img[y1, x0]
    Id = img[y1, x1]

    # Билинейная интерполяция
    out = (
        Ia * (1 - wx) * (1 - wy) +
        Ib * wx       * (1 - wy) +
        Ic * (1 - wx) * wy       +
        Id * wx       * wy
    )

    # Убираем фиктивный канал
    if channels == 1:
        out = out[:, :, 0]

    return out.astype(np.uint8)



img = Image.open("rgb.png").convert("RGB")
img_np = np.array(img)

new_h = 2000
new_w = 2000

resized = resize_bilinear_numpy(img_np, new_h, new_w)
Image.fromarray(resized).save("resized_bilinear_fast.png")

print("Готово!")
