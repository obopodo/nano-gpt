import os
from ast import mod
from pathlib import Path
from re import S

from dataset import *
from model import *
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif torch.mps.is_available():  # for Apple Silicon Macs
        return "mps"
    else:
        return "cpu"


DEVICE = get_device()
print("Using device:", DEVICE)


def train(
    data_train: torch.Tensor,
    data_val: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    context_size: int = 8,
    batch_size: int = 32,
    num_steps: int = 100,
    eval_interval: int = 100,
):
    model.train()
    for step in tqdm(range(num_steps), total=num_steps):
        if step % eval_interval == 0 or step == num_steps - 1:
            losses = estimate_loss(data_train, data_val, model)
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        x, y = get_batch(data_train, context_size=context_size, batch_size=batch_size)
        x, y = x.to(DEVICE), y.to(DEVICE)
        out, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 0:
            print("Init loss:", loss.item())

    print("Final loss:", loss.item())


@torch.no_grad()
def estimate_loss(data_train: torch.Tensor, data_val: torch.Tensor, model: nn.Module, eval_iters: int = 20):
    model.eval()
    out = {}
    for split, data in zip(["train", "val"], [data_train, data_val]):
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = get_batch(data, context_size=CONTEXT_SIZE, batch_size=BATCH_SIZE)
            x, y = x.to(DEVICE), y.to(DEVICE)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def save_model(path, model, optimizer, context_size, c2i, i2c):
    path = Path(path)
    os.makedirs(path.parent, exist_ok=True)
    save_path = path
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "c2i": c2i,
            "i2c": i2c,
            "context_size": context_size,
        },
        save_path,
    )
    print("Saved checkpoint to", save_path)


def load_model(model_path: str):
    checkpoint = torch.load(model_path)
    # model = BigramLM(vocab_size=len(checkpoint["c2i"]))
    model = SimpleTransformer(vocab_size=len(chars), context_size=CONTEXT_SIZE, embed_dims=EMBED_DIMS)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = AdamW(model.parameters())
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return model, optimizer, checkpoint["context_size"], checkpoint["c2i"], checkpoint["i2c"]


if __name__ == "__main__":
    INPUT_PATH = "input.txt"
    TRAIN_FRACTION = 0.9
    BATCH_SIZE = 64
    CONTEXT_SIZE = 256  # number of chars in a batch – context size
    EMBED_DIMS = 384  # 64 * (6 heads)
    N_BLOCKS = 6
    N_HEADS = 6

    TRAIN_STEPS = 5_000
    EVAL_INTERVAL = 500
    LEARNING_RATE = 3e-4
    DROPOUT = 0.2

    CHECKPOINT_PATH = "checkpoints/transformer_v6_huge.pt"
    LOAD_CHECKPOINT = False
    CONTINUE_TRAINING = False

    ########### Load and prepare data ###########

    input_text = read_text(INPUT_PATH)
    chars = extract_chars(input_text)
    c2i, i2c = make_token_maps(chars)

    data = torch.tensor(encode_tokens(input_text, c2i), dtype=torch.long)

    train_size = int(TRAIN_FRACTION * len(data))
    data_train = data[:train_size]
    data_val = data[train_size:]

    ########### Train model ###########

    if LOAD_CHECKPOINT:
        print(f"Loading existing model from {CHECKPOINT_PATH}...")
        model, optimizer, CONTEXT_SIZE, c2i, i2c = load_model(CHECKPOINT_PATH)
        model = model.to(DEVICE)
    if not LOAD_CHECKPOINT or CONTINUE_TRAINING:
        # model = BigramLM(vocab_size=len(chars))
        if not CONTINUE_TRAINING:
            model = SimpleTransformer(
                vocab_size=len(chars),
                context_size=CONTEXT_SIZE,
                embed_dims=EMBED_DIMS,
                n_blocks=N_BLOCKS,
                n_heads=N_HEADS,
                dropout=DROPOUT,
            )
        model = model.to(DEVICE)
        optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
        train(
            data_train,
            data_val,
            model,
            optimizer,
            context_size=CONTEXT_SIZE,
            batch_size=BATCH_SIZE,
            num_steps=TRAIN_STEPS,
            eval_interval=EVAL_INTERVAL,
        )

        save_model(CHECKPOINT_PATH, model, optimizer, CONTEXT_SIZE, c2i, i2c)

    context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    prediction = model.generate(context, max_new_tokens=5000)[0].tolist()
    print(decode_tokens(prediction, i2c))
