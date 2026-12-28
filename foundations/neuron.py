inputs = [0, 1, 2, 3, 4]
targets = [3, 7, 11, 15, 19]
learning_r = 0.01
w = 2
b = 1

for epoch in range(20):
    mean = 0
    g = 0
    gb = 0

    for i in range(len(inputs)):
        p = inputs[i] * w + b
        loss = (p - targets[i]) ** 2
        g += 2 * inputs[i] * (p - targets[i])
        gb += 2 * (p - targets[i])
        mean += loss

    mean = mean / len(inputs)
    g = g / len(inputs)
    gb = gb / len(inputs)
    w = w - learning_r * g
    b = b - learning_r * gb
    print(epoch + 1, mean, g, gb, w, b)
