# Train 64-32-10 digits MLP, quantise to int8, export files for the Verilog simulation.
import numpy as np, os
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

OUT = os.path.join(os.path.dirname(__file__), "..", "sim")
X, y = load_digits(return_X_y=True)  # 8x8 images, pixel values 0..16
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
clf = MLPClassifier(
    hidden_layer_sizes=(32,), activation="relu", max_iter=2000, random_state=0
)
clf.fit(Xtr / 16.0, ytr)
print("float accuracy:", clf.score(Xte / 16.0, yte))
W1, W2 = clf.coefs_[0].T, clf.coefs_[1].T  # shapes (32,64) and (10,32)
b1, b2 = clf.intercepts_
# --- int8 quantisation (symmetric, per tensor) ---
sx = 127 / 16.0  # input: pixel 0..16 -> 0..127
sw1 = 127 / np.abs(W1).max()
sw2 = 127 / np.abs(W2).max()
xq = lambda X: np.round(X * sx).astype(np.int32)
W1q = np.round(W1 * sw1).astype(np.int32)
W2q = np.round(W2 * sw2).astype(np.int32)
b1q = np.round(b1 * sx * sw1 / 16.0 * 16.0).astype(
    np.int32
)  # bias in accumulator scale (input real = X/16)
# real input = X/16 ; xq = X*sx = real*16*sx -> acc scale = 16*sx*sw1
b1q = np.round(b1 * 16 * sx * sw1).astype(np.int32)
# calibrate shift so hidden activations fit 0..127
acc1 = xq(Xtr) @ W1q.T + b1q
SHIFT1 = 0
while np.maximum(acc1, 0).max() >> SHIFT1 > 127:
    SHIFT1 += 1
sh = 16 * sx * sw1 / (2**SHIFT1)  # hidden real->int scale
b2q = np.round(b2 * sh * sw2).astype(np.int32)


def infer(Xraw):
    a = xq(Xraw) @ W1q.T + b1q
    h = np.clip(np.maximum(a, 0) >> SHIFT1, 0, 127)
    return h @ W2q.T + b2q


pred = infer(Xte).argmax(1)
print("int8 accuracy: ", (pred == yte).mean(), " SHIFT1 =", SHIFT1)
print(
    "weight ranges:",
    W1q.min(),
    W1q.max(),
    W2q.min(),
    W2q.max(),
    " bias max:",
    abs(b1q).max(),
    abs(b2q).max(),
)


def hx(a, bits):
    return (
        "\n".join(f"{int(v) & ((1<<bits)-1):0{bits//4}x}" for v in a.flatten()) + "\n"
    )


open(f"{OUT}/w1.hex", "w").write(hx(W1q, 8))
open(f"{OUT}/w2.hex", "w").write(hx(W2q, 8))
open(f"{OUT}/b1.hex", "w").write(hx(b1q, 32))
open(f"{OUT}/b2.hex", "w").write(hx(b2q, 32))
N = 100
open(f"{OUT}/x.hex", "w").write(hx(xq(Xte[:N]), 8))
open(f"{OUT}/golden.hex", "w").write(hx(pred[:N], 8))
open(f"{OUT}/shift.txt", "w").write(str(SHIFT1))
np.savez(
    f"{OUT}/model.npz",
    W1q=W1q,
    W2q=W2q,
    b1q=b1q,
    b2q=b2q,
    SHIFT1=SHIFT1,
    Xte=Xte,
    yte=yte,
)
print("exported", N, "test images")
