import os
import json
import torch
import pandas as pd
from PIL import Image
from tqdm import tqdm
from helpers.image_loader import decode_image
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Model Parameters
MAX_NEW_TOKENS = 2048
Temperature = 0.7
Top_p = 0.8

# Paths
MODEL_PATH = "/home2/models/gemma-3-4b-it"
DATASET_PATH = "data/Custom_data.parquet"
OUTPUT_DIR = "Results/Gemma_3_4B_IT"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "gemma3_outputs.jsonl")

df = pd.read_parquet(DATASET_PATH)

# model and processor
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = Gemma3ForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

def question_extractor(row_index):
    prompt_data = df.loc[row_index, 'prompt']
    system_prompt, user_question = "", ""
    
    for message in prompt_data:
        if message.get('role') == 'system':
            system_prompt = message.get('content', '')
        elif message.get('role') == 'user':
            user_question = message.get('content', '')
    full_prompt = system_prompt + "\n" + user_question
    return full_prompt.strip()

# Inference loop
with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
    for idx in tqdm(range(len(df)), desc="Inference Running"):
        try:
            row = df.iloc[idx]
            
            # Image, question, ground truth and image link extraction
            img = decode_image(row["images"])
            question = question_extractor(idx)
            ground_truth = row.get("extra_info", {}).get("answer", "")
            image_link = row["image_link"]
            
            # Format messages for model
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": question}
                    ]
                }
            ]
            
            # Process and generate
            inputs = processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            
            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    temperature=Temperature,
                    top_p=Top_p,
                    do_sample=True,
                )
            
            # Decode output (strip prompt tokens)
            trimmed = output_ids[0][len(inputs["input_ids"][0]):]
            output_text = processor.decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            
            # Result
            result = {
                "image_link": str(image_link),
                "input": question,
                "output": output_text.strip(),
                "gts": str(ground_truth)
            }
            fout.write(json.dumps(result, ensure_ascii=False) + "\n")
            
        except Exception as e:
            print(f"Error at index {idx}: {e}")
            continue

print(f"Inference Completed. Results saved to {OUTPUT_FILE}")