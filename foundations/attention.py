import math

scores = [-3, -1, 1, 2]


def softmax(scores):
    n = []
    m = 0
    for s in scores:
        e = math.e ** s
        n.append(e)
        m += e
    for i in range(len(n)):
        n[i] = n[i] / m
    return n


print(softmax(scores))
