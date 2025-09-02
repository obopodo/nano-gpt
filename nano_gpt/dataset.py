import torch


def read_text(path: str) -> str:
    "Read text from the given file path."
    with open(path, "r") as f:
        return f.read()


def extract_chars(text: str) -> list[str]:
    "Extract unique characters from the given text."
    return sorted(list(set(text)))


def make_token_maps(chars: list[str]) -> tuple[dict[str, int], dict[int, str]]:
    char_to_index = {c: i for i, c in enumerate(chars)}
    index_to_char = {i: c for i, c in enumerate(chars)}
    return char_to_index, index_to_char


def encode_tokens(text: str, char_to_index: dict[str, int]) -> list[int]:
    encoded_text = [char_to_index[c] for c in text]
    return encoded_text


def decode_tokens(tokens: list[int], index_to_char: dict[int, str]) -> str:
    decoded_text = [index_to_char[i] for i in tokens]
    return "".join(decoded_text)


def get_batch(data, context_size, batch_size) -> tuple[torch.Tensor, torch.Tensor]:
    start_idx = torch.randint(0, len(data) - context_size, (batch_size,))  # generate BATCH_SIZE random numbers
    x = torch.stack([data[i : i + context_size] for i in start_idx])
    y = torch.stack([data[i + 1 : i + context_size + 1] for i in start_idx])
    return x, y
