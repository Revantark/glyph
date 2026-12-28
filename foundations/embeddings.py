import random
from tokenizer import vocab, encode

embedding_dim = 4
embeddings = []

for i in range(len(vocab)):
    row = []

    for j in range(embedding_dim):
        row.append(random.uniform(-1, 1))

    embeddings.append(row)


def embed(sentence):
    embs = []
    token_ids = encode(sentence)
    for token_id in token_ids:
        embs.append(embeddings[token_id])
    return embs


def mean_pool(embs):
    pool = []
    if len(embs) == 0:
        return pool
    for i in range(len(embs[0])):
        m = 0
        for e in embs:
            m += e[i]
        m = m / len(embs)
        pool.append(m)
    return pool


print(mean_pool(embed("draw a circle")))
