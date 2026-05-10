import argparse
import struct
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# CLI arguments
# =========================
parser = argparse.ArgumentParser()

parser.add_argument("--model", type=str, default="integer_transformer_bytebased.pt")
parser.add_argument("--config", type=str, default="integer_transformer_bytebased_config.pt")

parser.add_argument("--count", type=int, default=1000000,
                    help="How many uint32 numbers to output")

parser.add_argument("--min_value", type=int, default=None,
                    help="Minimum allowed value (default: config uint32_min)")

parser.add_argument("--max_value", type=int, default=None,
                    help="Maximum allowed value (default: config uint32_max)")

parser.add_argument("--temperature", type=float, default=0.9,
                    help="Sampling temperature")

parser.add_argument("--top_k", type=int, default=10,
                    help="Top-k sampling. Use 0 to disable.")

parser.add_argument("--top_p", type=float, default=None,
                    help="Nucleus sampling. Example: 0.9. None disables.")

parser.add_argument("--presence_penalty", type=float, default=None,
                    help="Penalty for tokens already seen. None disables.")

parser.add_argument("--frequency_penalty", type=float, default=None,
                    help="Penalty based on token frequency. None disables.")

parser.add_argument("--stop_token", type=int, default=None,
                    help="Stop generation if this token is generated. None disables.")

parser.add_argument("--max_new_tokens", type=int, default=4000,
                    help="How many byte tokens to generate per round")

parser.add_argument("--progress_every", type=int, default=100000,
                    help="Write progress to stderr every N output numbers (0 disables)")

args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load config
# =========================
config = torch.load(args.config, map_location=device)

block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]

vocab_size = config.get("vocab_size", 258)
BOS = config.get("bos", config.get("BOS", 256))
EOS = config.get("eos", config.get("EOS", 257))
BYTES_PER_UINT32 = config.get("bytes_per_uint32", 4)
BYTE_ORDER = config.get("byte_order", "big")

default_min = config.get("uint32_min", 0)
default_max = config.get("uint32_max", 2**32 - 1)

min_value = default_min if args.min_value is None else args.min_value
max_value = default_max if args.max_value is None else args.max_value

top_k = None if args.top_k is None or args.top_k <= 0 else args.top_k

if args.count <= 0:
    raise ValueError("count must be > 0")

if min_value < 0:
    raise ValueError("min_value must be >= 0")

if max_value < min_value:
    raise ValueError("max_value must be >= min_value")

if args.top_p is not None and not (0 < args.top_p <= 1):
    raise ValueError("top_p must be in (0, 1]")

if args.stop_token is not None and not (0 <= args.stop_token < vocab_size):
    raise ValueError(f"stop_token must be between 0 and {vocab_size - 1}")

if max_value > 2**32 - 1:
    raise ValueError("max_value must be <= 4294967295")

if args.temperature <= 0:
    raise ValueError("temperature must be > 0")

if BYTES_PER_UINT32 != 4:
    raise ValueError("This generator expects 4 bytes per uint32")

if BYTE_ORDER not in ("big", "little"):
    raise ValueError("byte_order must be 'big' or 'little'")

# =========================
# Byte helpers
# =========================
def bytes_to_uint32(byte_tokens):
    """Convert 4 raw byte tokens into a uint32 integer."""
    if len(byte_tokens) != BYTES_PER_UINT32:
        raise ValueError(f"Expected {BYTES_PER_UINT32} bytes, got {len(byte_tokens)}")
    return int.from_bytes(bytes(byte_tokens), byteorder=BYTE_ORDER, signed=False)


def generated_tokens_to_uint32s(tokens):
    """
    Convert generated tokens into uint32 values.

    Special tokens are ignored. Only raw byte tokens 0..255 are grouped into
    chunks of 4. Any trailing incomplete chunk is ignored.
    """
    byte_tokens = [t for t in tokens if 0 <= t <= 255]
    usable = len(byte_tokens) - (len(byte_tokens) % BYTES_PER_UINT32)
    byte_tokens = byte_tokens[:usable]

    nums = []
    for i in range(0, len(byte_tokens), BYTES_PER_UINT32):
        nums.append(bytes_to_uint32(byte_tokens[i:i + BYTES_PER_UINT32]))
    return nums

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
            loss = F.cross_entropy(
                logits.view(B * T, vocab_size),
                targets.view(B * T)
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx,
        max_new_tokens,
        temperature=1.0,
        top_k=None,
        top_p=None,
        presence_penalty=None,
        frequency_penalty=None,
        stop_token=None,
    ):
        self.eval()

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            # Presence/frequency penalties
            if presence_penalty is not None or frequency_penalty is not None:
                for b in range(idx.shape[0]):
                    token_counts = torch.bincount(idx[b], minlength=vocab_size)

                    if presence_penalty is not None:
                        logits[b, token_counts > 0] -= presence_penalty

                    if frequency_penalty is not None:
                        logits[b] -= frequency_penalty * token_counts

            logits = logits / temperature

            # Top-k sampling
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                cutoff = v[:, [-1]]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))

            # Top-p / nucleus sampling
            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                sorted_indices_to_remove[:, 0] = False

                indices_to_remove = sorted_indices_to_remove.scatter(
                    1, sorted_indices, sorted_indices_to_remove
                )

                logits = logits.masked_fill(indices_to_remove, float("-inf"))

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if stop_token is not None and next_id.item() == stop_token:
                break

        return idx

# =========================
# Load model
# =========================
model = GPTIntegerModel().to(device)
model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()

# =========================
# Stream uint32 values
# =========================
written = 0
round_no = 0

while written < args.count:
    round_no += 1

    context = torch.tensor([[BOS]], dtype=torch.long, device=device)

    generated = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        stop_token=args.stop_token,
    )[0].tolist()

    # Drop the initial BOS. Any generated BOS/EOS tokens are ignored by the decoder.
    nums = generated_tokens_to_uint32s(generated[1:])
    nums = [n for n in nums if min_value <= n <= max_value]

    for n in nums:
        # Dieharder-style raw binary stream: little-endian uint32 output.
        sys.stdout.buffer.write(struct.pack("<I", n))
        written += 1

        if args.progress_every > 0 and written % args.progress_every == 0:
            print(
                f"written {written}/{args.count} uint32 values",
                file=sys.stderr,
                flush=True
            )

        if written >= args.count:
            break

sys.stdout.buffer.flush()
