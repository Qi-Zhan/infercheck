from pathlib import Path

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast
from transformers.models.phi.configuration_phi import PhiConfig
from transformers.models.phi.modeling_phi import PhiForCausalLM


CASE_DIR = Path("experiments/new/phi_qk_layernorm")
MODEL_DIR = CASE_DIR / "model"


def main():
    torch.manual_seed(0)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "<bos>": 2,
        "<eos>": 3,
        "Hello": 4,
        "world": 5,
        "my": 6,
        "name": 7,
        "is": 8,
        "test": 9,
    }

    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        bos_token="<bos>",
        eos_token="<eos>",
    )
    fast_tokenizer.save_pretrained(MODEL_DIR)

    config = PhiConfig(
        vocab_size=len(vocab),
        hidden_size=64,
        intermediate_size=128,
        n_inner=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        qk_layernorm=True,
        partial_rotary_factor=0.5,
        tie_word_embeddings=False,
        bos_token_id=vocab["<bos>"],
        eos_token_id=vocab["<eos>"],
    )

    model = PhiForCausalLM(config).eval()
    model.save_pretrained(MODEL_DIR, safe_serialization=True)


if __name__ == "__main__":
    main()
