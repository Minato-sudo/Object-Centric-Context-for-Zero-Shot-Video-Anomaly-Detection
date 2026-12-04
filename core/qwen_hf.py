"""Qwen2.5-VL through Hugging Face transformers, optionally 4-bit or 8-bit.

Drop-in replacement for the authors' functions/qwen_vllm_func.py: same four
functions, same prompts and messages. vLLM preallocates GPU memory and does not
fit Qwen2.5-VL-3B on an 8GB card, so generation goes through transformers.
"""
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

# Keyframes from 640x360 Avenue frames stay below this; caps tokens per image.
MAX_PIXELS = 640 * 480


# Copied verbatim from third_party/Paper-AnyAnomaly/functions/qwen_vllm_func.py,
# which cannot be imported without vLLM installed.
def make_instruction(cfg, keyword):
    instruction = f"""\
- **Task**: Evaluate whether the given image includes **{keyword}** on a scale from 0 to 1.
A score of 1 means **{keyword}** is clearly present in the image, while a score of 0 means **{keyword}** is not present at all.
For intermediate cases, assign a value between 0 and 1 based on the degree to which **{keyword}** is visible.
- **Consideration**: The key is whether **{keyword}** is present in the image, not its focus. Thus, if **{keyword}** is present, even if it is not the main focus, assign a higher score like 1.0.
- **{cfg.out_prompt}**: Provide the score as a float, rounded to one decimal place, including a brief reason for the score in **one short sentence**.
"""
    tc_instruction = f"""\
- **Task**: Evaluate whether the given image includes **{keyword}** on a scale from 0 to 1.
A score of 1 means **{keyword}** is clearly present in the image, while a score of 0 means **{keyword}** is not present at all.
For intermediate cases, assign a value between 0 and 1 based on the degree to which **{keyword}** is visible.
- **Context**: The given image represents a sequence (row 1 column 1 → row 1 column 2 → row 2 column 1 -> row 2 column 2) illustrating temporal progression.
- **Consideration**: The key is whether **{keyword}** is present in the image, not its focus. Thus, if **{keyword}** is present, even if it is not the main focus, assign a higher score like 1.0.
- **{cfg.out_prompt}**: Provide the score as a float, rounded to one decimal place, including a brief reason for the score in **one short sentence**.
"""
    return instruction, tc_instruction


def qwen_make_messages(image, instruction):
    return [
        {"role": "system", "content": "You are a vision anomaly detector."},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": instruction}]},
    ]


def load_lvlm(model_path, quant="4bit"):
    """Returns (model, processor, generate_kwargs); the third item stands in for vLLM's SamplingParams."""
    kwargs = {}
    if quant == "4bit":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    elif quant == "8bit":  # LLM.int8, closer to the authors' bf16 than NF4; vision tower stays bf16
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=["visual", "lm_head"])
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map="cuda:0", attn_implementation="sdpa", **kwargs
    ).eval()
    processor = AutoProcessor.from_pretrained(model_path, max_pixels=MAX_PIXELS)
    processor.tokenizer.padding_side = "left"

    # vLLM used temperature=0.1, top_p=0.001, which is greedy in practice.
    generate_kwargs = dict(do_sample=False, repetition_penalty=1.05, max_new_tokens=50)
    return model, processor, generate_kwargs


def lvlm_test(model, processor, generate_kwargs, message_list):
    texts = [processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in message_list]
    image_inputs, _ = process_vision_info(message_list)
    inputs = processor(text=texts, images=image_inputs, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, **generate_kwargs)
    out = out[:, inputs.input_ids.shape[1]:]
    return processor.batch_decode(out, skip_special_tokens=True)
