import struct
import math
import numpy as np
from PIL import Image
import os


Q_LUMA = np.array([
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68,109,103, 77],
    [24, 35, 55, 64, 81,104,113, 92],
    [49, 64, 78, 87,103,121,120,101],
    [72, 92, 95, 98,112,100,103, 99]
], dtype=int)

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

def zigzag_rect(mat):

    N, M = mat.shape
    result = []

    for s in range(N + M - 1):
        if s % 2 == 0:
            # вверх
            for i in range(s, -1, -1):
                j = s - i
                if 0 <= i < N and 0 <= j < M:
                    result.append(mat[i, j])
        else:
            # вниз
            for j in range(s, -1, -1):
                i = s - j
                if 0 <= i < N and 0 <= j < M:
                    result.append(mat[i, j])

    return result



def dc_difference(dc_list):

    if not dc_list:
        return []

    diff = [dc_list[0]]  

    for i in range(1, len(dc_list)):
        diff.append(dc_list[i] - dc_list[i - 1])

    return diff



def rle_ac(ac_list):
    

    result = []
    run = 0

    for val in ac_list:

        if val == 0:
            run += 1

            
            if run == 16:
                result.append((15, 0))
                run = 0

        else:
           
            result.append((run, int(val)))
            run = 0

  
    if run > 0:
        result.append((0, 0))

    return result

def category(value: int) -> int:
    if value == 0:
        return 0
    return int(np.floor(np.log2(abs(value)))) + 1

def encode_value(value: int, size: int) -> str:
    if size == 0:
        return ""
    if value >= 0:
        return format(value, f"0{size}b")
   
    mask = (1 << size) - 1
    return format((value - 1) & mask, f"0{size}b")

HUFF_DC_L = {
    0: "00",
    1: "010",
    2: "011",
    3: "100",
    4: "101",
    5: "110",
    6: "1110",
    7: "11110",
    8: "111110",
    9: "1111110",
    10: "11111110",
    11: "111111110",
}

HUFF_AC_L = {
    (0, 0):  "1010",             
    (0, 1):  "00",
    (0, 2):  "01",
    (0, 3):  "100",
    (0, 4):  "1011",
    (0, 5):  "11010",
    (0, 6):  "1111000",
    (0, 7):  "11111000",
    (0, 8):  "1111110110",
    (0, 9):  "1111111110000010",
    (0,10):  "1111111110000011",

    (1, 1):  "1100",
    (1, 2):  "11011",
    (1, 3):  "1111001",
    (1, 4):  "111110110",
    (1, 5):  "11111110110",
    (1, 6):  "1111111110000100",
    (1, 7):  "1111111110000101",
    (1, 8):  "1111111110000110",
    (1, 9):  "1111111110000111",
    (1,10):  "1111111110001000",

    (2, 1):  "11100",
    (2, 2):  "11111001",
    (2, 3):  "1111110111",
    (2, 4):  "111111110100",
    (2, 5):  "1111111110001001",
    (2, 6):  "1111111110001010",
    (2, 7):  "1111111110001011",
    (2, 8):  "1111111110001100",
    (2, 9):  "1111111110001101",
    (2,10):  "1111111110001110",

    (3, 1):  "111010",
    (3, 2):  "111110111",
    (3, 3):  "111111110101",
    (3, 4):  "1111111110001111",
    (3, 5):  "1111111110010000",
    (3, 6):  "1111111110010001",
    (3, 7):  "1111111110010010",
    (3, 8):  "1111111110010011",
    (3, 9):  "1111111110010100",
    (3,10):  "1111111110010101",

    (4, 1):  "111011",
    (4, 2):  "1111111000",
    (4, 3):  "1111111110010110",
    (4, 4):  "1111111110010111",
    (4, 5):  "1111111110011000",
    (4, 6):  "1111111110011001",
    (4, 7):  "1111111110011010",
    (4, 8):  "1111111110011011",
    (4, 9):  "1111111110011100",
    (4,10):  "1111111110011101",

    (5, 1):  "1111010",
    (5, 2):  "11111110111",
    (5, 3):  "1111111110011110",
    (5, 4):  "1111111110011111",
    (5, 5):  "1111111110100000",
    (5, 6):  "1111111110100001",
    (5, 7):  "1111111110100010",
    (5, 8):  "1111111110100011",
    (5, 9):  "1111111110100100",
    (5,10):  "1111111110100101",

    (6, 1):  "1111011",
    (6, 2):  "111111110110",
    (6, 3):  "1111111110100110",
    (6, 4):  "1111111110100111",
    (6, 5):  "1111111110101000",
    (6, 6):  "1111111110101001",
    (6, 7):  "1111111110101010",
    (6, 8):  "1111111110101011",
    (6, 9):  "1111111110101100",
    (6,10):  "1111111110101101",

    (7, 1):  "11111010",
    (7, 2):  "111111110111",
    (7, 3):  "1111111110101110",
    (7, 4):  "1111111110101111",
    (7, 5):  "1111111110110000",
    (7, 6):  "1111111110110001",
    (7, 7):  "1111111110110010",
    (7, 8):  "1111111110110011",
    (7, 9):  "1111111110110100",
    (7,10):  "1111111110110101",

    (8, 1):  "111111000",
    (8, 2):  "111111111000000",
    (8, 3):  "1111111110110110",
    (8, 4):  "1111111110110111",
    (8, 5):  "1111111110111000",
    (8, 6):  "1111111110111001",
    (8, 7):  "1111111110111010",
    (8, 8):  "1111111110111011",
    (8, 9):  "1111111110111100",
    (8,10):  "1111111110111101",

    (9, 1):  "111111001",
    (9, 2):  "1111111110111110",
    (9, 3):  "1111111110111111",
    (9, 4):  "1111111111000000",
    (9, 5):  "1111111111000001",
    (9, 6):  "1111111111000010",
    (9, 7):  "1111111111000013".replace("3","1"),  
    (9, 8):  "1111111111000100",
    (9, 9):  "1111111111000101",
    (9,10):  "1111111111000110",

    (10,1):  "111111010",
    (10,2):  "1111111111000111",
    (10,3):  "1111111111001000",
    (10,4):  "1111111111001001",
    (10,5):  "1111111111001010",
    (10,6):  "1111111111001011",
    (10,7):  "1111111111001100",
    (10,8):  "1111111111001101",
    (10,9):  "1111111111001110",
    (10,10): "1111111111001111",

    (11,1):  "1111111001",
    (11,2):  "1111111111010000",
    (11,3):  "1111111111010001",
    (11,4):  "1111111111010010",
    (11,5):  "1111111111010011",
    (11,6):  "1111111111010100",
    (11,7):  "1111111111010101",
    (11,8):  "1111111111010110",
    (11,9):  "1111111111010111",
    (11,10): "1111111111011000",

    (12,1):  "1111111010",
    (12,2):  "1111111111011001",
    (12,3):  "1111111111011010",
    (12,4):  "1111111111011011",
    (12,5):  "1111111111011100",
    (12,6):  "1111111111011101",
    (12,7):  "1111111111011110",
    (12,8):  "1111111111011111",
    (12,9):  "1111111111100000",
    (12,10): "1111111111100001",

    (13,1):  "11111111000",
    (13,2):  "1111111111100010",
    (13,3):  "1111111111100011",
    (13,4):  "1111111111100100",
    (13,5):  "1111111111100101",
    (13,6):  "1111111111100110",
    (13,7):  "1111111111100111",
    (13,8):  "1111111111101000",
    (13,9):  "1111111111101001",
    (13,10): "1111111111101010",

    (14,1):  "1111111111101011",
    (14,2):  "1111111111101100",
    (14,3):  "1111111111101101",
    (14,4):  "1111111111101110",
    (14,5):  "1111111111101111",
    (14,6):  "1111111111110000",
    (14,7):  "1111111111110001",
    (14,8):  "1111111111110010",
    (14,9):  "1111111111110011",
    (14,10): "1111111111110100",

    (15,0):  "11111111001",       
    (15,1):  "1111111111110101",
    (15,2):  "1111111111110110",
    (15,3):  "1111111111110111",
    (15,4):  "1111111111111000",
    (15,5):  "1111111111111001",
    (15,6):  "1111111111111010",
    (15,7):  "1111111111111011",
    (15,8):  "1111111111111100",
    (15,9):  "1111111111111101",
    (15,10): "1111111111111110",
}




def huffman_dc_size_from_diff(dc_diff: int) -> str:
  
    size = category(dc_diff)
    return HUFF_DC_L[size]




def huffman_ac_run_size(run: int, size: int) -> str:
   
    return HUFF_AC_L[(run, size)]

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

def scale_quant_table(Q, Quality):


    Quality = int(Quality)

    # 1. Вычисляем S по формуле ITU-T.81
    if Quality < 50:
        S = 5000 / Quality
    else:
        S = 200 - 2 * Quality

    # 2. Масштабируем таблицу
    Q_scaled = np.ceil((Q * S) / 100.0)

    # 3. Ограничиваем значения 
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



MAGIC = b"MYJPG01" 


class BitWriter:
    def __init__(self):
        self.buf = 0
        self.nbits = 0
        self.bytes = bytearray()

    def write_bits(self, bits: str):
        """bits — строка '0101...'"""
        for ch in bits:
            self.buf = (self.buf << 1) | (1 if ch == "1" else 0)
            self.nbits += 1
            if self.nbits == 8:
                self.bytes.append(self.buf)
                self.buf = 0
                self.nbits = 0

    def write_raw_bits(self, value: int, length: int):
        """Записать value в length бит (старшие биты первыми)."""
        if length == 0:
            return
        bits = format(value & ((1 << length) - 1), f"0{length}b")
        self.write_bits(bits)

    def flush(self):
        if self.nbits > 0:
            self.bytes.append(self.buf << (8 - self.nbits))
            self.buf = 0
            self.nbits = 0

    def get_bytes(self):
        self.flush()
        return bytes(self.bytes)


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0
        self.buf = 0
        self.nbits = 0

    def _read_byte(self):
        if self.pos >= len(self.data):
            return None
        b = self.data[self.pos]
        self.pos += 1
        return b

    def read_bit(self):
        if self.nbits == 0:
            b = self._read_byte()
            if b is None:
                return None
            self.buf = b
            self.nbits = 8
        self.nbits -= 1
        return (self.buf >> self.nbits) & 1

    def read_bits(self, n):
        v = 0
        for _ in range(n):
            b = self.read_bit()
            if b is None:
                return None
            v = (v << 1) | b
        return v

    def read_bits_as_str(self, n):
        s = ""
        for _ in range(n):
            b = self.read_bit()
            if b is None:
                return None
            s += "1" if b else "0"
        return s


def serialize_qtable(q):
    # q — numpy 8x8 int
    return q.astype(np.uint8).tobytes()

def deserialize_qtable(b):
    arr = np.frombuffer(b, dtype=np.uint8)
    return arr.reshape((8,8)).astype(int)


def zigzag_to_list(block):
    return zigzag_rect(block)

def list_to_block_zigzag(lst, N=8, M=8):
    # восстанавливаем блок N x M из списка длины N*M
    # используем обратный алгоритм зигзага
    out = np.zeros((N, M), dtype=float)
    idx = 0
    for s in range(N + M - 1):
        if s % 2 == 0:
            for i in range(s, -1, -1):
                j = s - i
                if 0 <= i < N and 0 <= j < M:
                    out[i, j] = lst[idx]
                    idx += 1
        else:
            for j in range(s, -1, -1):
                i = s - j
                if 0 <= i < N and 0 <= j < M:
                    out[i, j] = lst[idx]
                    idx += 1
    return out


def encode_block(block, q_matrix, prev_dc, bw: BitWriter):

    # 1. DCT
    coeffs = dct_matrix_transform(block)

    # 2. Квантование
    q = quantize_dct(coeffs, q_matrix)  # int 8x8

    # 3. DC
    dc = int(q[0,0])
    diff = dc - prev_dc
  
    size_code = huffman_dc_size_from_diff(diff)
    bw.write_bits(size_code)
  
    size = category(diff)
    if size > 0:
        amp = encode_value(diff, size)
        bw.write_bits(amp)

  
    ac = zigzag_to_list(q)[1:]  # 63 AC
    run = 0
    for val in ac:
        if val == 0:
            run += 1
            if run == 16:
                # ZRL
                zrl_code = HUFF_AC_L[(15,0)]
                bw.write_bits(zrl_code)
                run = 0
        else:
            size_ac = category(val)
            huff_code = huffman_ac_run_size(run, size_ac)
            bw.write_bits(huff_code)
            amp = encode_value(val, size_ac)
            bw.write_bits(amp)
            run = 0
    if run > 0:
        # EOB
        eob = HUFF_AC_L[(0,0)]
        bw.write_bits(eob)

    return dc


def decode_block(br: BitReader, q_matrix, prev_dc):
   
    inv_dc = {v:k for k,v in HUFF_DC_L.items()}
    s = ""
    while True:
        b = br.read_bit()
        if b is None:
            raise EOFError("Unexpected EOF while reading DC Huffman")
        s += "1" if b else "0"
        if s in inv_dc:
            size = inv_dc[s]
            break

    if size == 0:
        diff = 0
    else:
        bits = br.read_bits_as_str(size)
        if bits is None:
            raise EOFError("Unexpected EOF while reading DC amplitude")
      
        if bits[0] == "1":
            diff = int(bits, 2)
        else:
            mask = (1 << size) - 1
            diff = int(bits, 2) - mask
    dc = prev_dc + diff

   
    inv_ac = {v:k for k,v in HUFF_AC_L.items()}
    ac_list = []
    # читаем до 63 значений
    while len(ac_list) < 63:
      
        s = ""
        while True:
            b = br.read_bit()
            if b is None:
                raise EOFError("Unexpected EOF while reading AC Huffman")
            s += "1" if b else "0"
            if s in inv_ac:
                run_size = inv_ac[s]
                break
        run, size = run_size
        if run == 0 and size == 0:
           
            remaining = 63 - len(ac_list)
            ac_list.extend([0]*remaining)
            break
        if run == 15 and size == 0:
           
            ac_list.extend([0]*16)
            continue
       
        if size == 0:
            val = 0
        else:
            bits = br.read_bits_as_str(size)
            if bits is None:
                raise EOFError("Unexpected EOF while reading AC amplitude")
            if bits[0] == "1":
                val = int(bits, 2)
            else:
                mask = (1 << size) - 1
                val = int(bits, 2) - mask
      
        ac_list.extend([0]*run)
        ac_list.append(val)
    
    q_flat = [dc] + ac_list[:63]
  
    q_block = list_to_block_zigzag(q_flat, 8, 8)

    coeffs = dequantize_dct(q_block.astype(int), q_matrix)

    block_rec = idct_matrix_transform(coeffs)
    return block_rec, dc


def compress_image_to_file(input_path: str, out_file: str, quality: int = 50):
   
    pil_orig = Image.open(input_path)
    orig_mode = pil_orig.mode  # "RGB", "L", "1", ...

    if orig_mode == "RGB":
        orig_mode_code = 0
    elif orig_mode == "L":
        orig_mode_code = 1
    elif orig_mode == "1":
        orig_mode_code = 2
    else:
        orig_mode_code = 0

    # Подготовка массивов и размеры
    if orig_mode_code == 0:
        img_rgb = pil_orig.convert("RGB")
        rgb = np.array(img_rgb)
        h, w = rgb.shape[:2]
        ycbcr = rgb_to_ycbcr(rgb).astype(np.float32)
        ycbcr_shifted = ycbcr.copy()
        ycbcr_shifted[..., 0] -= 128.0
        ycbcr_shifted[..., 1] -= 128.0
        ycbcr_shifted[..., 2] -= 128.0
    else:
        img_gray = pil_orig.convert("L")
        gray = np.array(img_gray).astype(np.float32)
        h, w = gray.shape[:2]
        y_shifted = gray - 128.0
        ycbcr_shifted = None

    
    Qy = scale_quant_table(Q_LUMA, quality)
    Qc = Qy.copy()

   
    def pad_blockwise_fill_mean(channel):
       
        H, W = channel.shape
        Hpad = (8 - (H % 8)) % 8
        Wpad = (8 - (W % 8)) % 8
        Hp = H + Hpad
        Wp = W + Wpad

        padded = np.zeros((Hp, Wp), dtype=channel.dtype)
        padded[:H, :W] = channel

        # Проходим по блокам 8x8
        for by in range(0, Hp, 8):
            for bx in range(0, Wp, 8):
                y0, x0 = by, bx
                y1_exist = min(by + 8, H)
                x1_exist = min(bx + 8, W)
             
                if (y1_exist - y0 == 8) and (x1_exist - x0 == 8):
                    continue
                
                existing = channel[y0:y1_exist, x0:x1_exist]
                if existing.size == 0:
                    fill_val = 0.0
                else:
                    fill_val = float(np.round(existing.mean()))
                
                padded[y0:by+8, x0:bx+8] = fill_val
                padded[y0:y1_exist, x0:x1_exist] = existing

        return padded


    channels = []
    if orig_mode_code == 0:
    
        for ch in range(3):
            channel = ycbcr_shifted[..., ch]
            channel_padded = pad_blockwise_fill_mean(channel)
            blocks = split_into_blocks_8x8(channel_padded)
            channels.append((blocks, channel_padded.shape[0], channel_padded.shape[1]))
    else:
        channel = y_shifted
        channel_padded = pad_blockwise_fill_mean(channel)
        blocks = split_into_blocks_8x8(channel_padded)
        channels.append((blocks, channel_padded.shape[0], channel_padded.shape[1]))

    # Кодируем блоки в битстримы
    channel_streams = []
    for idx, (blocks, Hc, Wc) in enumerate(channels):
        bw = BitWriter()
        prev_dc = 0
        qmat = Qy if idx == 0 else Qc
        for b in blocks:
            prev_dc = encode_block(b, qmat, prev_dc, bw)
        bits = bw.get_bytes()
        num_blocks = len(blocks)
        length_bits = len(bits) * 8
        channel_streams.append((num_blocks, length_bits, bits))

    # Запись файла
    with open(out_file, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", w, h))
        f.write(struct.pack("<B", 1))  
        f.write(struct.pack("<B", int(quality)))
        f.write(struct.pack("<B", orig_mode_code)) 

        # таблицы квантования
        f.write(serialize_qtable(Qy))
        f.write(serialize_qtable(Qc))
        f.write(serialize_qtable(Qc))

        # число закодированных каналов (1 или 3)
        num_encoded_channels = len(channel_streams)
        f.write(struct.pack("<B", num_encoded_channels))

        # потоки каналов
        for num_blocks, length_bits, bits in channel_streams:
            f.write(struct.pack("<I", num_blocks))
            f.write(struct.pack("<I", length_bits))
            f.write(bits)

    print(f"Compressed saved to {out_file} (orig_mode={orig_mode}, channels={num_encoded_channels})")



def decompress_image_from_file(in_file: str, out_path: str):

    with open(in_file, "rb") as f:
        data = f.read()

    pos = 0
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError("Not a valid file (magic mismatch)")
    pos += len(MAGIC)

    w, h = struct.unpack_from("<II", data, pos)
    pos += 8
    colorspace = struct.unpack_from("<B", data, pos)[0]; pos += 1
    quality = struct.unpack_from("<B", data, pos)[0]; pos += 1
    orig_mode_code = struct.unpack_from("<B", data, pos)[0]; pos += 1

    # таблицы квантования
    qy_bytes = data[pos:pos+64]; pos += 64
    qc1_bytes = data[pos:pos+64]; pos += 64
    qc2_bytes = data[pos:pos+64]; pos += 64
    Qy = deserialize_qtable(qy_bytes)
    Qc1 = deserialize_qtable(qc1_bytes)
    Qc2 = deserialize_qtable(qc2_bytes)

    # читаем число закодированных каналов 
    if pos < len(data):
        num_encoded_channels = struct.unpack_from("<B", data, pos)[0]
        pos += 1
    else:
        num_encoded_channels = 3

    # читаем потоки
    channels_blocks = []
    for ch in range(num_encoded_channels):
        if pos + 8 > len(data):
            raise ValueError("Unexpected EOF while reading channel headers")
        num_blocks = struct.unpack_from("<I", data, pos)[0]; pos += 4
        length_bits = struct.unpack_from("<I", data, pos)[0]; pos += 4
        length_bytes = (length_bits + 7) // 8
        bits = data[pos:pos+length_bytes]; pos += length_bytes
        channels_blocks.append((num_blocks, length_bits, bits))

    # декодируем каждый канал
    reconstructed_channels = []
    for idx, (num_blocks, length_bits, bits) in enumerate(channels_blocks):
        br = BitReader(bits)
        qmat = Qy if idx == 0 else Qc1
        blocks = []
        prev_dc = 0
        for i in range(num_blocks):
            block_rec, prev_dc = decode_block(br, qmat, prev_dc)
            blocks.append(block_rec)
        # восстановление размеров и merge
        Hc = h
        Wc = w
        Hpad = (8 - (Hc % 8)) % 8
        Wpad = (8 - (Wc % 8)) % 8
        Hc_p = Hc + Hpad
        Wc_p = Wc + Wpad
        channel_img = merge_blocks_8x8(blocks, Hc_p, Wc_p)
        channel_img = channel_img[:Hc, :Wc]
        channel_img = channel_img + 128.0
        reconstructed_channels.append(channel_img)


    if orig_mode_code == 0:
        
        if len(reconstructed_channels) != 3:
            raise ValueError("File claims RGB but contains different number of channels")
        y = reconstructed_channels[0]
        cb = reconstructed_channels[1]
        cr = reconstructed_channels[2]
        ycbcr = np.stack([y, cb, cr], axis=-1).astype(np.float32)
        ycbcr = np.clip(ycbcr, 0, 255).astype(np.uint8)
        rgb = ycbcr_to_rgb(ycbcr)
        Image.fromarray(rgb).save(out_path)
        print(f"Decompressed saved to {out_path} (RGB)")

    elif orig_mode_code == 1:
        
        y = reconstructed_channels[0]
        y = np.clip(y, 0, 255).astype(np.uint8)
        Image.fromarray(y, mode="L").save(out_path)
        print(f"Decompressed saved to {out_path} (L)")

    elif orig_mode_code == 2:
       
        y = reconstructed_channels[0]
        y = np.clip(y, 0, 255).astype(np.uint8)
        bw = (y >= 128).astype(np.uint8) * 255
        Image.fromarray(bw, mode="L").convert("1").save(out_path)
        print(f"Decompressed saved to {out_path} (1-bit)")

    else:
        raise ValueError(f"Unknown orig_mode_code={orig_mode_code}")


if __name__ == "__main__":

    compress_image_to_file("rgb_bw.png", "rgb_bw_out.bin", quality=50)
    decompress_image_from_file("rgb_bw_out.bin", "rgb_bw_reconstructed.png")
    print("1 успешно")
    compress_image_to_file("rgb_bw_dither.png", "rgb_bw_dither_out.bin", quality=50)
    decompress_image_from_file("rgb_bw_dither_out.bin", "rgb_bw_dither_reconstructed.png")
    print("2 успешно")
    compress_image_to_file("rgb_gray.png", "rgb_gray_out.bin", quality=50)
    decompress_image_from_file("rgb_gray_out.bin", "rgb_gray_reconstructed.png")
    print("3 успешно")
    compress_image_to_file("rgb.png", "rgb_out.bin", quality=50)
    decompress_image_from_file("rgb_out.bin", "rgb_reconstructed.png")
    print("4 успешно")
    compress_image_to_file("Lenna.png", "Lenna_out.bin", quality=50)
    decompress_image_from_file("Lenna_out.bin", "Lenna_reconstructed.png")
    print("5 успешно")