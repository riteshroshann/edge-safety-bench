"""A random two-layer Qwen3 and a one-token-per-byte tokenizer, so that tests need no download."""

import torch
from transformers import BatchEncoding, Qwen3Config, Qwen3ForCausalLM


class Bytes:
    pad_token_id = 0

    def apply_chat_template(self, chat, tokenize, add_generation_prompt, enable_thinking):
        return "".join(f"<{m['role']}>{m['content']}\n" for m in chat) + "<assistant>"

    def __call__(self, texts, return_tensors, padding, add_special_tokens):
        rows = [list(t.encode()) for t in texts]
        width = max(map(len, rows))
        ids = torch.tensor([[0] * (width - len(r)) + r for r in rows])
        return BatchEncoding({"input_ids": ids, "attention_mask": (ids != 0).long()})

    def decode(self, ids, skip_special_tokens):
        return bytes(i for i in ids.tolist() if i).decode("latin-1")


def tiny_model():
    torch.manual_seed(0)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        bos_token_id=None,
        eos_token_id=None,
    )
    return Qwen3ForCausalLM(config).eval(), Bytes()
