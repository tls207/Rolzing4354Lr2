import numpy as np

def scale_quant_table(Q, Quality):
  

    Quality = int(Quality)

    # 1. Вычисляем S по формуле ITU-T.81
    if Quality < 50:
        S = 5000 / Quality
    else:
        S = 200 - 2 * Quality

    # 2. Масштабируем таблицу
    Q_scaled = np.ceil((Q * S) / 100.0)

    # 3. Ограничиваем значения (JPEG требует 1..255)
    Q_scaled = np.clip(Q_scaled, 1, 255)

    return Q_scaled.astype(int)




if __name__ == "__main__":
    Q_LUMA = np.array([
        [16,11,10,16,24,40,51,61],
        [12,12,14,19,26,58,60,55],
        [14,13,16,24,40,57,69,56],
        [14,17,22,29,51,87,80,62],
        [18,22,37,56,68,109,103,77],
        [24,35,55,64,81,104,113,92],
        [49,64,78,87,103,121,120,101],
        [72,92,95,98,112,100,103,99]
    ])

    Q10 = scale_quant_table(Q_LUMA, 10)
    Q50 = scale_quant_table(Q_LUMA, 50)
    Q90 = scale_quant_table(Q_LUMA, 90)

    print("Q10:\n", Q10)
    print("Q50:\n", Q50)
    print("Q90:\n", Q90)
