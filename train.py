
import json
import random
from pathlib import Path

import torch
import torch.nn as nn

# ==========================================
# Krypton AI - Training Engine 0.2
# Character-level Vanilla RNN
# Random initialization - No pretrained model
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "dataset.txt"
MODEL_PATH = BASE_DIR / "model.json"

HIDDEN_SIZE = 64
SEQUENCE_LENGTH = 64
EPOCHS = 100
LEARNING_RATE = 0.003

random.seed(42)
torch.manual_seed(42)

device = torch.device("cpu")

# 1. Load dataset

if not DATASET_PATH.exists():
    raise FileNotFoundError("dataset.txt not found")

text = DATASET_PATH.read_text(
    encoding="utf-8"
).strip()

if len(text) < 200:
    raise ValueError(
        "Dataset is too small. Add more training text."
    )

# 2. Build vocabulary

vocab = sorted(set(text))

char_to_index = {
    char: index
    for index, char in enumerate(vocab)
}

encoded = torch.tensor(
    [char_to_index[char] for char in text],
    dtype=torch.long,
    device=device
)

vocab_size = len(vocab)

print("Krypton AI Training Engine 0.2")
print("--------------------------------")
print("Characters:", len(text))
print("Vocabulary:", vocab_size)
print("Hidden size:", HIDDEN_SIZE)

# 3. Define RNN

class KryptonRNN(nn.Module):

    def __init__(self, vocab_size, hidden_size):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size
        )

        self.rnn = nn.RNN(
            input_size=hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            nonlinearity="tanh"
        )

        self.output = nn.Linear(
            hidden_size,
            vocab_size
        )

    def forward(self, inputs, hidden=None):

        embedded = self.embedding(inputs)

        result, hidden = self.rnn(
            embedded,
            hidden
        )

        logits = self.output(result)

        return logits, hidden


model = KryptonRNN(
    vocab_size,
    HIDDEN_SIZE
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.CrossEntropyLoss()

# 4. Prepare sequences

usable_length = (
    (len(encoded) - 1) // SEQUENCE_LENGTH
) * SEQUENCE_LENGTH

if usable_length < SEQUENCE_LENGTH:
    raise ValueError("Not enough training data.")

inputs = encoded[:usable_length].reshape(
    -1,
    SEQUENCE_LENGTH
)

targets = encoded[1:usable_length + 1].reshape(
    -1,
    SEQUENCE_LENGTH
)

# 5. Training

print("\nStarting training...\n")

model.train()

for epoch in range(EPOCHS):

    total_loss = 0.0

    order = torch.randperm(inputs.size(0))

    for batch_index in order:

        x = inputs[batch_index].unsqueeze(0)
        y = targets[batch_index].unsqueeze(0)

        optimizer.zero_grad()

        predictions, _ = model(x)

        loss = loss_function(
            predictions.reshape(-1, vocab_size),
            y.reshape(-1)
        )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / inputs.size(0)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"- Loss: {average_loss:.4f}"
        )

# 6. Export JavaScript-compatible weights

model.eval()

with torch.no_grad():

    embedding = model.embedding.weight
    recurrent = model.rnn.weight_hh_l0
    input_weights = model.rnn.weight_ih_l0

    recurrent_bias = model.rnn.bias_hh_l0
    input_bias = model.rnn.bias_ih_l0

    output_weights = model.output.weight
    output_bias = model.output.bias

    # Wx layout: [vocab_size, hidden_size]
    # Do NOT transpose this matrix.

    wx = embedding @ input_weights.T

    # Wh layout expected by JavaScript:
    # [hidden_size, hidden_size], transposed.

    wh = recurrent.T

    # Wy layout: [hidden_size, vocab_size]

    wy = output_weights.T

    result = {
        "format": "krypton-rnn-v1",
        "vocab": vocab,
        "hidden_size": HIDDEN_SIZE,

        "Wx": wx.reshape(-1).tolist(),
        "Wh": wh.reshape(-1).tolist(),

        "bh": (
            input_bias + recurrent_bias
        ).tolist(),

        "Wy": wy.reshape(-1).tolist(),
        "by": output_bias.tolist()
    }

    MODEL_PATH.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            separators=(",", ":")
        ),
        encoding="utf-8"
    )
import os

if not os.path.exists("model.json"):
    raise RuntimeError("model.json was not created")

if os.path.getsize("model.json") == 0:
    raise RuntimeError("model.json is empty")

print("Krypton AI model generated successfully!")
print("Model size:", os.path.getsize("model.json"), "bytes")
print("\nTraining completed successfully.")
print("Model:", MODEL_PATH)
print("Vocabulary:", vocab_size)
print("Hidden size:", HIDDEN_SIZE)
