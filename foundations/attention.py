import math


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


def dot_product(a, b):
    if len(a) != len(b):
        raise ValueError("lens should be same")
    dot = 0
    for q, k in zip(a, b):
        dot += q * k
    return dot


query = [0, 1]

keys = [
    [0.1, 0.1],  # draw
    [0.0, 0.1],  # a
    [0.9, 0.1],  # blue
    [0.1, 0.9]   # circle
]


def attention_weights(query, keys):
    scores = []
    for k in keys:
        scores.append(dot_product(query, k))
    return softmax(scores)


values = keys


def attention(query, keys, values):
    weights = attention_weights(query, keys)
    output = []

    for i in range(len(values[0])):
        m = 0

        for j in range(len(values)):
            m += weights[j] * values[j][i]

        output.append(m)

    return output


def self_attention(embeddings):
    o = []
    for em in embeddings:
        o.append(attention(em, embeddings, embeddings))
    return o


print(self_attention(keys))
