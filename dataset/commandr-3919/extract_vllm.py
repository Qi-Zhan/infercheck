from vllm import LLM, SamplingParams
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import gc
import torch

def main():
    os.environ['TOKENIZERS_PARALLELISM']="false"

    model_id = "CohereForAI/c4ai-command-r-v01"
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    target_seq_len=8192+20
    max_new_tokens=20
    base_prompt_len=22
    num_extra_tokens=target_seq_len - base_prompt_len - max_new_tokens

    messages=[
        {"role": "user", "content": "My favorite word is \"Chicken\".\n" +
                                    "Blah " +
                                    "\nWhat is my favorite word?\n" 
        }
    ]

    input_ids  = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")
    print(f"Tokens (incl. template): {input_ids.shape[1]}")

    vllm_model = LLM(model=model_id, tokenizer=model_id, tensor_parallel_size=1, max_model_len=100, load_format="dummy")

    samplingparams = SamplingParams(max_tokens=max_new_tokens, temperature=0.3, skip_special_tokens=False)

    output = vllm_model.generate(prompt_token_ids=[ input_ids[0].tolist() ], sampling_params=samplingparams)

    tot_tokens=target_seq_len-max_new_tokens+len(output[0].outputs[0].token_ids)
    print(f"vLLM output: {output[0].outputs[0]} ({tot_tokens} total tokens)")

if __name__ == "__main__":
    main()