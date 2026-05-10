import random
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# Config
# =========================
device = "cuda" if torch.cuda.is_available() else "cpu"

batch_size = 64
block_size = 256
n_embd = 256
n_head = 8
n_layer = 6
dropout = 0.1
learning_rate = 3e-4
max_iters = 15000
eval_interval = 300
eval_iters = 100

model_path = "integer_transformer_bytebased.pt"
config_path = "integer_transformer_bytebased_config.pt"

UINT32_MIN = 0
UINT32_MAX = 2**32 - 1
BYTES_PER_UINT32 = 4

# =========================
# Vocabulary
# =========================
# Tokens 0..255 are raw byte values.
# 256 and 257 are special tokens.
BOS = 256
EOS = 257
vocab_size = 258


def uint32_to_bytes(n: int):
    """Convert uint32 integer to 4 byte tokens (big-endian)."""
    if not (UINT32_MIN <= n <= UINT32_MAX):
        raise ValueError(f"Value {n} is outside uint32 range")
    return list(n.to_bytes(BYTES_PER_UINT32, byteorder="big", signed=False))


def bytes_to_uint32(byte_tokens):
    """Convert 4 byte tokens back to a uint32 integer."""
    if len(byte_tokens) != BYTES_PER_UINT32:
        raise ValueError(f"Expected {BYTES_PER_UINT32} bytes, got {len(byte_tokens)}")
    for b in byte_tokens:
        if not (0 <= b <= 255):
            raise ValueError(f"Invalid byte token: {b}")
    return int.from_bytes(bytes(byte_tokens), byteorder="big", signed=False)


def encode_integer_sequence(nums):
    """Encode a list of uint32 integers into a flat list of byte tokens."""
    out = [BOS]
    for n in nums:
        out.extend(uint32_to_bytes(n))
    out.append(EOS)
    return out


def decode_integer_sequence(tokens, drop_special=True, strict=False):
    """
    Decode tokens back into uint32 integers.

    If strict=True, raises an error when the payload length is not divisible by 4.
    Otherwise, trailing incomplete bytes are ignored.
    """
    payload = []
    for t in tokens:
        if t in (BOS, EOS) and drop_special:
            continue
        if 0 <= t <= 255:
            payload.append(t)
        elif strict:
            raise ValueError(f"Invalid token during decode: {t}")

    remainder = len(payload) % BYTES_PER_UINT32
    if remainder != 0:
        if strict:
            raise ValueError(
                f"Token payload length {len(payload)} is not divisible by {BYTES_PER_UINT32}"
            )
        payload = payload[: len(payload) - remainder]

    nums = []
    for i in range(0, len(payload), BYTES_PER_UINT32):
        nums.append(bytes_to_uint32(payload[i : i + BYTES_PER_UINT32]))
    return nums


def pretty_decode(tokens):
    """Human-readable decode helper for samples."""
    return " ".join(str(n) for n in decode_integer_sequence(tokens))


# =========================
# Synthetic dataset over full uint32 range
# =========================
def make_integer_sequence(min_len=10, max_len=40, lo=UINT32_MIN, hi=UINT32_MAX):
    length = random.randint(min_len, max_len)
    return [random.randint(lo, hi) for _ in range(length)]



def build_corpus(num_sequences=25000):
    all_ids = []
    for _ in range(num_sequences):
        nums = make_integer_sequence()
        ids = encode_integer_sequence(nums)
        all_ids.extend(ids)
    return torch.tensor(all_ids, dtype=torch.long)


# One long stream of byte tokens.
data = build_corpus()
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]



def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(0, len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i : i + block_size] for i in ix])
    y = torch.stack([d[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model):
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(split)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


# =========================
# Transformer
# =========================
class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = (q @ k.transpose(-2, -1)) * (k.shape[-1] ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        return wei @ v


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTIntegerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[Block() for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok = self.token_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(B * T, vocab_size), targets.view(B * T))

        return logits, loss


# =========================
# Train
# =========================
model = GPTIntegerModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("Using device:", device)
print(f"Training on uint32 range: {UINT32_MIN} .. {UINT32_MAX}")
print(f"Encoding: {BYTES_PER_UINT32} byte tokens per integer + BOS/EOS")
print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

for it in range(max_iters):
    if it % eval_interval == 0:
        losses = estimate_loss(model)
        print(f"iter {it}: train {losses['train']:.4f} | val {losses['val']:.4f}")

    xb, yb = get_batch("train")
    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# =========================
# Save model and config
# =========================
torch.save(model.state_dict(), model_path)

config = {
    "block_size": block_size,
    "n_embd": n_embd,
    "n_head": n_head,
    "n_layer": n_layer,
    "dropout": dropout,
    "vocab_size": vocab_size,
    "bos": BOS,
    "eos": EOS,
    "bytes_per_uint32": BYTES_PER_UINT32,
    "uint32_min": UINT32_MIN,
    "uint32_max": UINT32_MAX,
    "byte_order": "big",
}
torch.save(config, config_path)

print(f"Saved model to {model_path}")
print(f"Saved config to {config_path}")
