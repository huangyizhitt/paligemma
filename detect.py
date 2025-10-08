import re
from PIL import Image, ImageDraw
import torch
import fire     # need fire lib

from processing_paligemma import PaliGemmaProcessor
from modeling_gemma import KVCache, PaliGemmaForConditionalGeneration
from utils import load_hf_model

def move_inputs_to_device(model_inputs: dict, device: str):
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
    return model_inputs

def get_model_inputs(
    processor: PaliGemmaProcessor, prompt: str, image_file_path: str, device: str
):
    image = Image.open(image_file_path)      
    # 仅处理3通道，如果有四通道得转换一下
    if image.mode != "RGB":
        image = image.convert("RGB")
    images = [image]
    prompts = [prompt]
    model_inputs = processor(text=prompts, images=images)
    model_inputs = move_inputs_to_device(model_inputs, device)
    return model_inputs

def _sample_top_p(probs: torch.Tensor, p: float):
    # (B, vocab_size)
    probs_sort, probs_idx = torch.sort(probs, dim=-1, descending=True)
    # (B, vocab_size)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    # (B, vocab_size)
    # (Substracting "probs_sort" shifts the cumulative sum by 1 position to the right before masking)
    mask = probs_sum - probs_sort > p
    # Zero out all the probabilities of tokens that are not selected by the Top P
    probs_sort[mask] = 0.0
    # Redistribute the probabilities so that they sum up to 1.
    probs_sort.div_(probs_sort.sum(dim=-1, keepdim=True))
    # Sample a token (its index) from the top p distribution
    next_token = torch.multinomial(probs_sort, num_samples=1)
    # Get the token position in the vocabulary corresponding to the sampled index
    next_token = torch.gather(probs_idx, -1, next_token)
    return next_token

def detect_inference(
    model: PaliGemmaForConditionalGeneration,
    processor: PaliGemmaProcessor,
    device: str,
    prompt: str,
    image_file_path: str,
    max_tokens_to_generate: int,
    temperature: float,
    top_p: float,
    do_sample: bool      
):
    print(prompt)
     
    model_inputs = get_model_inputs(processor, prompt, image_file_path, device)
    input_ids = model_inputs["input_ids"]
    attention_mask = model_inputs["attention_mask"]
    pixel_values = model_inputs["pixel_values"]

    kv_cache = KVCache()

    # Generate tokens until you see the stop token
    stop_token = processor.tokenizer.eos_token_id
    generated_tokens = []

    for _ in range(max_tokens_to_generate):
        # Get the model outputs
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            kv_cache=kv_cache,
        )
        kv_cache = outputs["kv_cache"]
        next_token_logits = outputs["logits"][:, -1, :]
        # Sample the next token
        if do_sample:
            # Apply temperature
            next_token_logits = torch.softmax(next_token_logits / temperature, dim=-1)
            next_token = _sample_top_p(next_token_logits, top_p)
        else:
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
        assert next_token.size() == (1, 1)
        next_token = next_token.squeeze(0)  # Remove batch dimension
        generated_tokens.append(next_token)
        # Stop if the stop token has ben generated
        if next_token.item() == stop_token:
            break
        # Append the next token to the input
        input_ids = next_token.unsqueeze(-1)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), device=input_ids.device)], dim=-1
        )
    
    generated_tokens = torch.cat(generated_tokens, dim=-1)
    # Decode the generated tokens
    decoded = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
    print(decoded)
    return decoded

def draw_bboxes_from_loc(data: str, img_path: str, save_path: str = None):
    """
    从形如 <loc0527><loc0137><loc0948><loc0293> 的字符串中提取坐标，
    按照 (y_min, x_min, y_max, x_max) 解释，映射到图像尺寸后画框。

    Args:
        data (str): 包含 <loc****> 的字符串，可以有多组。
        img_path (str): 输入图像路径。
        save_path (str, optional): 保存结果的路径。如果为 None 就直接显示。
    """
    # 1. 提取所有数字
    all_coords = list(map(int, re.findall(r"<loc(\d+)>", data)))
    
    if len(all_coords) % 4 != 0:
        raise ValueError("坐标数量不是4的倍数，请检查输入！")
    
    # 2. 读取图像
    img = Image.open(img_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    height, width = img.height, img.width

    # 3. 每4个一组，绘制矩形框
    for i in range(0, len(all_coords), 4):
        y_min, x_min, y_max, x_max = all_coords[i:i+4]
        print(y_min, x_min, y_max, x_max)

        # 映射到图像坐标
        y_min = int(y_min / 1024 * height)
        x_min = int(x_min / 1024 * width)
        y_max = int(y_max / 1024 * height)
        x_max = int(x_max / 1024 * width)

        # 画矩形框（绿色）
        draw.rectangle([x_min, y_min, x_max, y_max], outline="green", width=3)

    # 4. 保存或显示
    if save_path:
        img.save(save_path)
        print(f"结果已保存到 {save_path}")
    else:
        img.show()
        

def main(
    model_path: str = None,
    prompt: str = None,
    image_file_path: str = None,
    max_tokens_to_generate: int = 100,
    temperature: float = 0.8,
    top_p: float = 0.9,
    do_sample: bool = False,
    only_cpu: bool = False,
):
    device = "cpu"

    if not only_cpu:
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"

    print("Device in use", device)

    print(f"Loading model")
    model, tokenizer = load_hf_model(model_path, device)
    model = model.to(device).eval()

    num_image_tokens = model.config.vision_config.num_image_tokens
    image_size = model.config.vision_config.image_size
    processor = PaliGemmaProcessor(tokenizer, num_image_tokens, image_size)

    print("Running inference")
    with torch.no_grad():
        data = detect_inference(
            model,
            processor,
            device,
            prompt,
            image_file_path,
            max_tokens_to_generate,
            temperature,
            top_p,
            do_sample
        )

        draw_bboxes_from_loc(data=data, img_path=image_file_path)

if __name__ == "__main__":
    fire.Fire(main)