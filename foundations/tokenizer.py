sentences = [
    "draw a circle",
    "create a rectangle",
    "make a diamond",
    "add a circle"
]

vocab = {"<UNK>": 0}
reverse_vocab = {0: "<UNK>"}
count = 1

for s in sentences:
    for ss in s.split():
        if ss in vocab:
            continue
        vocab[ss] = count
        reverse_vocab[count] = ss
        count = count + 1



def encode(sentence):
    ids = []
    for word in sentence.split():
        ids.append(vocab.get(word, 0))
    return ids


def decode(ids):
    words = []
    for token_id in ids:
        words.append(reverse_vocab.get(token_id, "<UNK>"))
    return " ".join(words)


print(encode("draw a blue circle"))
print(decode(encode("draw a blue circle")))
