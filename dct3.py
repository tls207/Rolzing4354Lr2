import math
import numpy as np
from PIL import Image

def split_into_blocks_8x8(img):
    H, W = img.shape
    blocks = []
    for y in range(0, H, 8):
        for x in range(0, W, 8):
            blocks.append(img[y:y+8, x:x+8])
    return blocks


def merge_blocks_8x8(blocks, H, W):
    img = np.zeros((H, W), dtype=float)
    idx = 0
    for y in range(0, H, 8):
        for x in range(0, W, 8):
            img[y:y+8, x:x+8] = blocks[idx]
            idx += 1
    return img



def dct_2d_naive(block):
    N, M = block.shape
    result = np.zeros((N, M), dtype=float)

    def alpha(k, n):
        return math.sqrt(1/n) if k == 0 else math.sqrt(2/n)

    for u in range(N):
        for v in range(M):
            s = 0.0
            for x in range(N):
                for y in range(M):
                    s += block[x, y] * \
                         math.cos((2*x + 1) * u * math.pi / (2*N)) * \
                         math.cos((2*y + 1) * v * math.pi / (2*M))
            result[u, v] = alpha(u, N) * alpha(v, M) * s

    return result


def idct_2d_naive(coeffs):
    N, M = coeffs.shape
    result = np.zeros((N, M), dtype=float)

    def alpha(k, n):
        return math.sqrt(1/n) if k == 0 else math.sqrt(2/n)

    for x in range(N):
        for y in range(M):
            s = 0.0
            for u in range(N):
                for v in range(M):
                    s += alpha(u, N) * alpha(v, M) * coeffs[u, v] * \
                         math.cos((2*x + 1) * u * math.pi / (2*N)) * \
                         math.cos((2*y + 1) * v * math.pi / (2*M))
            result[x, y] = s

    return result


def dct_matrix(n=8):
    A = np.zeros((n, n), dtype=float)
    for u in range(n):
        for x in range(n):
            alpha = math.sqrt(1/n) if u == 0 else math.sqrt(2/n)
            A[u, x] = alpha * math.cos((2*x + 1) * u * math.pi / (2*n))
    return A


def dct_matrix_transform(block):
    n = block.shape[0]
    A = dct_matrix(n)
    return A @ block @ A.T


def idct_matrix_transform(coeffs):
    n = coeffs.shape[0]
    A = dct_matrix(n)
    return A.T @ coeffs @ A



def quantize_dct(dct_coeffs, q_matrix):
    return np.round(dct_coeffs / q_matrix).astype(int)


def dequantize_dct(quantized_coeffs, q_matrix):
    return quantized_coeffs * q_matrix




