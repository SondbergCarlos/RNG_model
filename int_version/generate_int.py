import argparse
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

# =========================
# CLI arguments
# =========================
parser = argparse.ArgumentParser()

parser.add_argument("--model", type=str, default="integer_transformer.pt")
parser.add_argument("--config", type=str, default="integer_transformer_config.pt")

parser.add_argument("--count", type=int, default=20,
                    help="How many integers to return")

parser.add_argument("--min_value", type=int, default=None,
                    help="Minimum allowed value (default: config uint32_min)")

parser.add_argument("--max_value", type=int, default=None,
                    help="Maximum allowed value (default: config uint32_max)")

parser.add_argument("--temperature", type=float, default=0.9,
                    help="Sampling temperature")

parser.add_argument("--top_k", type=int, default=10,
                    help="Top-k sampling. Use 0 or negative to disable.")

parser.add_argument("--top_p", type=float, default=None,
                    help="Nucleus sampling. None disables it.")

parser.add_argument("--presence_penalty", type=float, default=None,
                    help="Penalty for tokens already seen. None disables it.")

parser.add_argument("--frequency_penalty", type=float, default=None,
                    help="Penalty based on token frequency. None disables it.")

parser.add_argument("--stop_token", type=int, default=None,
                    help="Token id that stops generation. None means use EOS from config.")

parser.add_argument("--max_new_tokens", type=int, default=300,
                    help="How many character tokens to generate per attempt")

parser.add_argument("--max_attempts", type=int, default=20,
                    help="Maximum generation attempts if filtering removes values")

parser.add_argument("--prompt", type=str, default="",
                    help="Optional numeric text prompt, e.g. '123 456 '")

args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# Load config from training script
# =========================
config = torch.load(args.config, map_location=device)

block_size = config["block_size"]
n_embd = config["n_embd"]
n_head = config["n_head"]
n_layer = config["n_layer"]
dropout = config["dropout"]

vocab = config["vocab"]
stoi = config["stoi"]
itos = config["itos"]
vocab_size = len(vocab)

# Training file saves uppercase keys.
BOS = config["BOS"]
EOS = config["EOS"]
UINT32_MIN = config.get("uint32_min", 0)
UINT32_MAX = config.get("uint32_max", 2**32 - 1)

min_value = UINT32_MIN if args.min_value is None else args.min_value
max_value = UINT32_MAX if args.max_value is None else args.max_value


def validate_args():
    if min_value < UINT32_MIN:
        raise ValueError(f"min_value must be >= {UINT32_MIN}")
    if max_value > UINT32_MAX:
        raise ValueError(f"max_value must be <= {UINT32_MAX}")
    if max_value < min_value:
        raise ValueError("max_value must be >= min_value")
    if args.count <= 0:
        raise ValueError("count must be > 0")
    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    if args.top_p is not None and not (0 < args.top_p <= 1):
        raise ValueError("top_p must be between 0 and 1")
    if args.stop_token is not None and not (0 <= args.stop_token < vocab_size):
        raise ValueError(f"stop_token must be between 0 and {vocab_size - 1}")
    invalid_prompt_chars = [c for c in args.prompt if c not in stoi]
    if invalid_prompt_chars:
        raise ValueError(f"Prompt contains characters not in vocabulary: {invalid_prompt_chars}")


validate_args()

# =========================
# Character/integer helpers
# =========================
def encode(s: str):
    return [stoi[c] for c in s]


def decode(ids):
    return "".join(itos[int(i)] for i in ids)


def decode_integer_sequence(tokens, drop_special=True):
    """
    Decode generated character tokens back into integers.

    Training data format is:
        <BOS>123 456 789\n<EOS>

    So this extracts decimal digit runs from decoded text.
    """
    chars = []
    for t in tokens:
        t = int(t)
        if drop_special and t in (BOS, EOS):
            continue
        ch = itos.get(t)
        if ch is not None and ch not in ("<BOS>", "<EOS>"):
            chars.append(ch)

    text = "".join(chars)
    return [int(x) for x in re.findall(r"\d+", text)]

# =========================
# Transformer architecture - matches training file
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

        if stop_token is None:
            stop_token = EOS

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]

            if presence_penalty is not None or frequency_penalty is not None:
                for b in range(idx.shape[0]):
                    token_counts = torch.bincount(idx[b], minlength=logits.size(-1)).to(logits.device)
                    if presence_penalty is not None:
                        logits[b] -= (token_counts > 0).float() * presence_penalty
                    if frequency_penalty is not None:
                        logits[b] -= token_counts.float() * frequency_penalty

            logits = logits / temperature

            if top_k is not None and top_k > 0:
                k = min(top_k, logits.size(-1))
                v, _ = torch.topk(logits, k)
                cutoff = v[:, [-1]]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))

            if top_p is not None:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                sorted_probs = F.softmax(sorted_logits, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False

                indices_to_remove = torch.zeros_like(logits, dtype=torch.bool)
                indices_to_remove.scatter_(1, sorted_indices, sorted_indices_to_remove)
                logits = logits.masked_fill(indices_to_remove, float("-inf"))

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)

            if next_id.item() == stop_token:
                break

        return idx

# =========================
# Load model
# =========================
model = GPTIntegerModel().to(device)
model.load_state_dict(torch.load(args.model, map_location=device))
model.eval()

# =========================
# Generate integers from character tokens
# =========================
numbers = []
attempts = 0
top_k = None if args.top_k is None or args.top_k <= 0 else args.top_k
stop_token = EOS if args.stop_token is None else args.stop_token

prompt_ids = [BOS] + encode(args.prompt)

while len(numbers) < args.count and attempts < args.max_attempts:
    context = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    generated = model.generate(
        context,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=top_k,
        top_p=args.top_p,
        presence_penalty=args.presence_penalty,
        frequency_penalty=args.frequency_penalty,
        stop_token=stop_token,
    )[0].tolist()

    found = decode_integer_sequence(generated, drop_special=True)
    found = [n for n in found if min_value <= n <= max_value]

    numbers.extend(found)
    attempts += 1

numbers = numbers[:args.count]

print("Generated integers:")
print(numbers)
