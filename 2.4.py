import numpy as np


def category(value: int) -> int:
    if value == 0:
        return 0
    return int(np.floor(np.log2(abs(value)))) + 1

def encode_value(value: int, size: int) -> str:
    if size == 0:
        return ""
    if value >= 0:
        return format(value, f"0{size}b")
    # отрицательные — инвертируем биты (JPEG правило)
    mask = (1 << size) - 1
    return format((value - 1) & mask, f"0{size}b")


def dc_difference(dc_list):
    if not dc_list:
        return []
    diff = [dc_list[0]]
    for i in range(1, len(dc_list)):
        diff.append(dc_list[i] - dc_list[i - 1])
    return diff



def vlc_dc(dc_diff: int) -> str:
    size = category(dc_diff)
    size_bits = format(size, "04b")      # 4 бита под категорию
    amp_bits = encode_value(dc_diff, size)
    return size_bits + amp_bits

def vlc_dc_block(dc_list):
    diffs = dc_difference(dc_list)
    out = ""
    for d in diffs:
        out += vlc_dc(d)
    return out


def rle_vlc_ac(ac_list):
    result = ""
    run = 0

    for val in ac_list:
        if val == 0:
            run += 1
            if run == 16:
                result += "11110000"   # ZRL
                run = 0
        else:
            size = category(val)
            run_bits = format(run, "04b")
            size_bits = format(size, "04b")
            amp_bits = encode_value(val, size)
            result += run_bits + size_bits + amp_bits
            run = 0

    # EOB
    if run > 0:
        result += "00000000"

    return result

