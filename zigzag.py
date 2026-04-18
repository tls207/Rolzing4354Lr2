import numpy as np


def zigzag_square(mat):

    N = mat.shape[0]
    result = []

    for s in range(2 * N - 1):
        if s % 2 == 0:
            # вверх
            for i in range(s, -1, -1):
                j = s - i
                if i < N and j < N:
                    result.append(mat[i, j])
        else:
            # вниз
            for j in range(s, -1, -1):
                i = s - j
                if i < N and j < N:
                    result.append(mat[i, j])

    return result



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



if __name__ == "__main__":
    # Квадратная матрица 4×4
    A = np.arange(16).reshape(4, 4)
    print("Квадратная 4×4:")
    print(A)
    print("Зигзаг:", zigzag_square(A))

    # Прямоугольная матрица 3×5
    B = np.arange(15).reshape(3, 5)
    print("\nПрямоугольная 3×5:")
    print(B)
    print("Зигзаг:", zigzag_rect(B))
