"""Train a small network to read handwritten digits.

    gpux examples/digits.py -- --lr 0.01
    gpux race examples/digits.py lr=1,0.1,0.01,0.001
"""

import argparse
import time

import torch
from sklearn.datasets import load_digits
from torch import nn

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.01)
parser.add_argument("--epochs", type=int, default=150)
parser.add_argument("--batch-size", type=int, default=256)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.manual_seed(args.seed)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"training on {device} with lr={args.lr}")

# 1,797 images of 8x8 pixels, bundled with scikit-learn. The same split every time.
digits = load_digits()
x = torch.tensor(digits.images, dtype=torch.float32).unsqueeze(1) / 16
y = torch.tensor(digits.target)
order = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))
x, y = x[order].to(device), y[order].to(device)
x_train, y_train, x_test, y_test = x[:1400], y[:1400], x[1400:], y[1400:]

model = nn.Sequential(
    nn.Conv2d(1, 64, 3, padding=1), nn.ReLU(),
    nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Flatten(), nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, 10),
).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9)
loss_fn = nn.CrossEntropyLoss()

start = time.time()
for epoch in range(1, args.epochs + 1):
    model.train()
    for batch in torch.randperm(len(x_train), device=device).split(args.batch_size):
        loss = loss_fn(model(x_train[batch]), y_train[batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    if epoch % max(1, args.epochs // 5) == 0:
        print(f"epoch {epoch}: loss {loss.item():.4f}")

model.eval()
with torch.no_grad():
    accuracy = (model(x_test).argmax(1) == y_test).float().mean().item()

torch.save(model.state_dict(), "digits.pt")  # comes back to runs/
print(f"trained in {time.time() - start:.1f}s")
print(f"GPUX_METRIC accuracy={accuracy:.4f}")
