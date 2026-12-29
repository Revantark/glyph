import math

from embeddings import embed, mean_pool, embedding_dim
from projections import create_matrix, project
from attention import softmax

shapes = ["circle", "rectangle", "diamond"]
actions = ["draw", "create", "make", "add"]

inputs = []
targets = []

for i in range(len(shapes)):
    for a in actions:
        inputs.append(a + " a " + shapes[i])
        targets.append(i)


def sentence_vector(sentence):
    embs = embed(sentence)
    return mean_pool(embs)


W = create_matrix(embedding_dim, len(shapes))


def predict(sentence):
    X = sentence_vector(sentence)
    scores = project(X, W)
    m = max(scores)
    i = scores.index(m)
    return shapes[i]


def cross_entropy(probabilities, target):
    return -math.log(probabilities[target])


if __name__ == "__main__":
    sentence = inputs[0]
    target = targets[0]

    X = sentence_vector(sentence)
    scores = project(X, W)
    probabilities = softmax(scores)
    loss = cross_entropy(probabilities, target)

    print(sentence)
    print(probabilities)
    print(loss)
