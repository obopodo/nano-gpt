import torch
from torch import nn

# Let's implement attention as a simple averaging of all the tokens from past to present
torch.manual_seed(1337)
B, T, C = 4, 5, 32
x = torch.randn(B, T, C)
# x = torch.ones((B, T, C))


# Version 1: Naive implementation with loops
x_bow_1 = torch.zeros((B, T, C))  # bow stands here for bag-of-words
for b in range(B):
    for t in range(T):
        x_prev = x[b, : t + 1]  # (t, C) # get all the tokens from first to present
        x_bow_1[b, t, :] = torch.mean(x_prev, dim=0)  # our new representation of the input

# print(x_bow_1[1])


# Version 2: More clever implementation using matrix multiplication
weights = torch.tril(torch.ones(T, T))  # lower-triangular matrix filled with ones
weights = weights / weights.sum(1, keepdim=True)  # normalize rows so it'll be averaging instead of summation
x_bow_2 = (
    weights @ x
)  # (T, T) @ (B, T, C) -> (B, T, C) @ (B, T, C) -> (B, T, C) # the batch dim of weights will be added by pytorch internally
# print(x_bow_2[1])

# Version 3: Use softmax instead of manual normalization
# This way is better as we have weights as logits - "interactions strengths" between tokens
tril = torch.tril(torch.ones(T, T))
weights = torch.zeros((T, T))
weights = weights.masked_fill(tril == 0, float("-inf"))
weights = weights.softmax(dim=-1)
x_bow_3 = weights @ x
# print(x_bow_3[1])
# print(weights)

# print(torch.allclose(x_bow_1, x_bow_2))
# print(torch.allclose(x_bow_2, x_bow_3))


# 4. Self-Attention
head_dim = 16
query = nn.Linear(C, head_dim, bias=False)
key = nn.Linear(C, head_dim, bias=False)
value = nn.Linear(C, head_dim, bias=False)
q: torch.Tensor = query(x)  # (B, T, head_dim)
k: torch.Tensor = key(x)  # (B, T, head_dim)
v: torch.Tensor = value(x)  # (B, T, head_dim)
weights = q @ k.transpose(-2, -1)  # (B, T, head_dim) @ (B, head_dim, T) -> (B, T, T)
weights = weights.masked_fill(tril == 0, float("-inf"))
print(weights[0])
weights = weights.softmax(dim=-1)
x_bow_4 = weights @ v * head_dim**-0.5
print(weights[0])
print(x_bow_4[0])
print(x_bow_4.shape)
