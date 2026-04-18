import numpy as np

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

            # ZRL — Zero Run Length (15 нулей подряд)
            if run == 16:
                result.append((15, 0))
                run = 0

        else:
            # Ненулевой коэффициент - записываем (run, value)
            result.append((run, int(val)))
            run = 0

    # Если в конце остались только нули - EOB
    if run > 0:
        result.append((0, 0))

    return result


