from turtle import forward

import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(1337)


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        # idx - token index in the vocabulary
        logits = self.token_embedding_table(idx)  # (B, T, C)
        # B - batch size, T - time - sequence length, C - channels - vocab size

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # cross_entropy expects channel dimension second. So it's easier just to flatten first two
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: int, max_new_tokens: int):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            logits, loss = self(idx)
            logits = logits[:, -1, :]  # (B, C) - focus only on the last element and reshape
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, idx_next], dim=1)  # append sampled index to the running sequence: (B, T+1)
        return idx


class Head(nn.Module):

    def __init__(
        self,
        head_dim: int,
        embed_dims: int,
        context_size: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.head_dim = head_dim
        self.query = nn.Linear(embed_dims, head_dim, bias=False)
        self.key = nn.Linear(embed_dims, head_dim, bias=False)
        self.value = nn.Linear(embed_dims, head_dim, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(context_size, context_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        B, T, C = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        weights = q @ k.transpose(-2, -1) * C**-0.5  # TODO: try normalization by self.head_dim instead of C
        weights = weights.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        weights = weights.softmax(dim=-1)
        weights = self.dropout(weights)
        out = weights @ v  # (B, T, head_dim)
        return out


class MultiHeadAttention(nn.Module):

    def __init__(self, num_heads: int, embed_dims: int, context_size: int, dropout: float = 0.1):
        super().__init__()
        head_dim = embed_dims // num_heads
        self.heads = nn.ModuleList(
            [
                Head(head_dim=head_dim, embed_dims=embed_dims, context_size=context_size, dropout=dropout)
                for _ in range(num_heads)
            ]
        )
        self.proj = nn.Linear(embed_dims, embed_dims)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FeedForward(nn.Module):

    def __init__(self, embed_dims: int, dropout: float = 0.1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(embed_dims, 4 * embed_dims),
            nn.ReLU(),
            nn.Linear(4 * embed_dims, embed_dims),  # proj
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.layer(x)


class Block(nn.Module):

    def __init__(self, num_heads: int, embed_dims: int, context_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            embed_dims=embed_dims,
            context_size=context_size,
            dropout=dropout,
        )
        self.fwd = FeedForward(embed_dims=embed_dims, dropout=dropout)
        self.ln1 = nn.LayerNorm(embed_dims)
        self.ln2 = nn.LayerNorm(embed_dims)

    def forward(self, x: torch.Tensor):
        x = self.ln1(x)
        x = x + self.attention(x)
        x = self.ln2(x)
        x = x + self.fwd(x)
        return x


class SimpleTransformer(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embed_dims: int = 32,
        context_size: int = 64,
        n_blocks: int = 4,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.context_size = context_size
        self.token_embedding_table = nn.Embedding(vocab_size, embed_dims)
        self.position_embedding_table = nn.Embedding(context_size, embed_dims)
        self.blocks = nn.Sequential(
            *[
                Block(num_heads=n_heads, embed_dims=embed_dims, context_size=context_size, dropout=dropout)
                for _ in range(n_blocks)
            ]
        )
        self.layernorm = nn.LayerNorm(embed_dims)
        self.lm_head = nn.Linear(embed_dims, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        # B - batch size, T - time - sequence length, C - channels - embedding dims
        # idx - token index in the vocabulary
        B, T = idx.shape
        token_embeds = self.token_embedding_table(idx)  # (B, T, C)
        position_embeds = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, C)
        x = token_embeds + position_embeds  # (B, T, C) - broadcasting position embeddings to all batch elements
        x = self.blocks(x)
        x = self.layernorm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size) # embed C != vocab_size in general

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            # cross_entropy expects channel dimension second. So it's easier just to flatten first two
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx: int, max_new_tokens: int):
        # idx is (B, T) array of indices in the current context
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_size :]  # (B, context_size)
            logits, loss = self(idx_cond)
            logits = logits[:, -1, :]  # (B, C) - focus only on the last element and reshape
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat([idx, idx_next], dim=1)  # append sampled index to the running sequence: (B, T+1)
        return idx
