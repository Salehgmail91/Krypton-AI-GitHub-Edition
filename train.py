import json
import math
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Krypton AI 0.2.0
# Small GPT-style Transformer trained from scratch.

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset.txt"
MODEL_PATH = BASE_DIR / "model.json"

SEED = 42
BLOCK_SIZE = 128
BATCH_SIZE = 32
STEPS = 1500
LEARNING_RATE = 0.0003
D_MODEL = 64
HEADS = 4
LAYERS = 2
DROPOUT = 0.1

random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cpu")


class AttentionHead(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(D_MODEL, head_size, bias=False)
        self.query = nn.Linear(D_MODEL, head_size, bias=False)
        self.value = nn.Linear(D_MODEL, head_size, bias=False)
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE))
        )

    def forward(self, x):
        batch, length, channels = x.shape

        k = self.key(x)
        q = self.query(x)
        v = self.value(x)

        weights = q @ k.transpose(-2, -1)
        weights = weights * (k.shape[-1] ** -0.5)

        weights = weights.masked_fill(
            self.mask[:length, :length] == 0,
            float("-inf")
        )

        weights = F.softmax(weights, dim=-1)
        return weights @ v


class MultiHeadAttention(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = D_MODEL // HEADS

        self.heads = nn.ModuleList([
            AttentionHead(head_size)
            for _ in range(HEADS)
        ])

        self.projection = nn.Linear(D_MODEL, D_MODEL)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        result = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )
        return self.dropout(self.projection(result))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL * 4),
            nn.GELU(),
            nn.Linear(D_MODEL * 4, D_MODEL),
            nn.Dropout(DROPOUT)
        )

    def forward(self, x):
        return self.network(x)


class TransformerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = MultiHeadAttention()
        self.feed_forward = FeedForward()
        self.norm1 = nn.LayerNorm(D_MODEL)
        self.norm2 = nn.LayerNorm(D_MODEL)

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        x = x + self.feed_forward(self.norm2(x))
        return x


class KryptonTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(256, D_MODEL)
        self.position_embedding = nn.Embedding(BLOCK_SIZE, D_MODEL)

        self.blocks = nn.Sequential(
            *[TransformerBlock() for _ in range(LAYERS)]
        )

        self.final_norm = nn.LayerNorm(D_MODEL)
        self.output = nn.Linear(D_MODEL, 256)

    def forward(self, tokens, targets=None):
        batch, length = tokens.shape

        positions = torch.arange(length, device=device)

        x = (
            self.token_embedding(tokens)
            + self.position_embedding(positions)
        )

        x = self.blocks(x)
        x = self.final_norm(x)

        logits = self.output(x)

        loss = None

        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, 256),
                targets.reshape(-1)
            )

        return logits, loss


def get_batch(data):
    starts = torch.randint(
        0,
        len(data) - BLOCK_SIZE - 1,
        (BATCH_SIZE,)
    )

    x = torch.stack([
        data[i:i + BLOCK_SIZE]
        for i in starts
    ])

    y = torch.stack([
        data[i + 1:i + BLOCK_SIZE + 1]
        for i in starts
    ])

    return x.to(device), y.to(device)


def export_model(model):
    weights = {}

    for name, tensor in model.state_dict().items():
        weights[name] = (
            tensor.detach()
            .cpu()
            .float()
            .reshape(-1)
            .tolist()
        )

    result = {
        "format": "krypton-transformer-v2",
        "vocab_size": 256,
        "block_size": BLOCK_SIZE,
        "d_model": D_MODEL,
        "heads": HEADS,
        "layers": LAYERS,
        "weights": weights
    }

    temporary = MODEL_PATH.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False)

    temporary.replace(MODEL_PATH)


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError("dataset.txt پیدا نشد.")

    text = DATA_PATH.read_text(encoding="utf-8").strip()

    if len(text) < 500:
        raise ValueError("داده آموزشی کافی نیست.")

    raw = text.encode("utf-8")
    data = torch.tensor(list(raw), dtype=torch.long)

    if len(data) <= BLOCK_SIZE + 1:
        raise ValueError("طول داده برای آموزش کافی نیست.")

    model = KryptonTransformer().to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    print("Krypton AI 0.2.0")
    print("Architecture: GPT-style Transformer")
    print("Training from random initialization")
    print("Training bytes:", len(data))
    print("Parameters:", sum(p.numel() for p in model.parameters()))

    model.train()

    for step in range(STEPS):
        x, y = get_batch(data)

        _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0
        )

        optimizer.step()

        if (step + 1) % 100 == 0:
            print(
                f"Step {step + 1}/{STEPS} "
                f"| Loss: {loss.item():.4f}"
            )

    model.eval()
    export_model(model)

    with MODEL_PATH.open("r", encoding="utf-8") as file:
        check = json.load(file)

    if check.get("format") != "krypton-transformer-v2":
        raise RuntimeError("اعتبارسنجی مدل ناموفق بود.")

    print("Model exported successfully.")
    print("Model size:", MODEL_PATH.stat().st_size, "bytes")


if __name__ == "__main__":
    main()