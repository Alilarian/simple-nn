"""
A very small neural network, written to be read top to bottom.

Task:  classify 2D points into two classes ("two moons" shape).
Model: 2 inputs -> 16 hidden -> 16 hidden -> 1 output (a tiny MLP).
Data:  generated right here, so there is nothing to download.
"""

import math

import torch
from torch import nn

# ---------------------------------------------------------------------------
# 1. Pick the device. On a CHPC GPU node this will be "cuda", on a laptop "cpu".
# ---------------------------------------------------------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
if device == "cuda":
    print(f"GPU name:     {torch.cuda.get_device_name(0)}")

torch.manual_seed(0)  # same random numbers every run -> reproducible results


# ---------------------------------------------------------------------------
# 2. Make the data: two interleaving half-circles ("moons") with a bit of noise.
#    Each point is (x, y); the label is 0 for the top moon, 1 for the bottom.
# ---------------------------------------------------------------------------
def make_moons(n_per_class, noise=0.15):
    angle = torch.rand(n_per_class) * math.pi          # angles from 0 to 180 degrees
    top = torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
    bottom = torch.stack([1 - torch.cos(angle), 0.5 - torch.sin(angle)], dim=1)

    x = torch.cat([top, bottom])                       # shape: (2 * n_per_class, 2)
    x = x + noise * torch.randn_like(x)                # jiggle the points
    y = torch.cat([torch.zeros(n_per_class), torch.ones(n_per_class)])
    return x, y.unsqueeze(1)                           # y shape: (2 * n_per_class, 1)


x_train, y_train = make_moons(1000)
x_test, y_test = make_moons(250)

# Move the data onto the GPU (a no-op copy if we are on the CPU).
x_train, y_train = x_train.to(device), y_train.to(device)
x_test, y_test = x_test.to(device), y_test.to(device)


# ---------------------------------------------------------------------------
# 3. Define the model: a stack of layers.
#    Linear = multiply by weights and add a bias.
#    ReLU   = "set negatives to zero"; this is what lets the network learn curves.
#    The last layer outputs one raw number (a "logit"); > 0 means class 1.
# ---------------------------------------------------------------------------
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
).to(device)

loss_fn = nn.BCEWithLogitsLoss()                       # "how wrong am I?" for 2 classes
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # "how do I get less wrong?"


# ---------------------------------------------------------------------------
# 4. Train. Every epoch does the same four steps:
#      predict -> measure the error -> compute gradients -> update the weights
# ---------------------------------------------------------------------------
def accuracy(x, y):
    with torch.no_grad():                              # no gradients needed to just evaluate
        predictions = (model(x) > 0).float()           # logit > 0  ->  class 1
        return (predictions == y).float().mean().item()


for epoch in range(1, 201):
    logits = model(x_train)                            # 1. predict
    loss = loss_fn(logits, y_train)                    # 2. measure the error

    optimizer.zero_grad()                              # clear gradients from last epoch
    loss.backward()                                    # 3. compute gradients (backprop)
    optimizer.step()                                   # 4. update the weights

    if epoch % 20 == 0:
        print(f"epoch {epoch:3d} | loss {loss.item():.4f} | "
              f"train acc {accuracy(x_train, y_train):.3f}")


# ---------------------------------------------------------------------------
# 5. Check on data the model has never seen, then save it.
# ---------------------------------------------------------------------------
print(f"\nTest accuracy: {accuracy(x_test, y_test):.3f}")

torch.save(model.state_dict(), "model.pt")
print("Saved weights to model.pt")
