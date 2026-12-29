import random

embedding_dim = 4


def create_matrix(rows, cols):
    o = []
    for i in range(rows):
        r = []
        for j in range(cols):
            num = random.uniform(-1, 1)
            r.append(num)
        o.append(r)
    return o


def project(vector, matrix):
    o = []
    for i in range(len(matrix[0])):
        v = 0
        for j in range(len(matrix)):
            v += vector[j] * matrix[j][i]
        o.append(v)
    return o


X = [0, 0.5, 0.5, 0]

W_Q = [
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [2, 4, 6, 8],
    [1, 3, 5, 7]
]

print(project(X, W_Q))
