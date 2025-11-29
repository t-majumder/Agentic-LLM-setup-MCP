import os
import json
import torch
import pandas as pd
from tqdm import tqdm
from transformers import AutoProcessor, AutoTokenizer, Gemma3ForConditionalGeneration
from helpers.image_loader import decode_image
from helpers.tool_call_extractor import extract_tool_calls
from helpers.tool_registry import ToolRegistry

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============= CONFIG =============
MODEL_PATH = "/home2/models/gemma-3-4b-it"
TOOLS_CONFIG_PATH = "config/tool_config.yaml"
DATASET_PATH = "data/Custom_data.parquet"
OUTPUT_DIR = "Results/Gemma_3_4B_IT"
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "gemma3_Multi_turn_tool_outputs.jsonl")

MAX_TURNS = 16
MAX_NEW_TOKENS = 2048
Temperature = 0.7
Top_p = 0.8
ENABLED_TOOLS = ["perception_tool", "captioning_tool", "ocr_tool", "detection_tool"]

# ============= AGENT =============
def run_agent(image, question, tool_registry):
    conversation = []
    
    # Turn 1: With image
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": question}
        ]
    }]
    
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.inference_mode():
        output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                   temperature=Temperature, top_p=Top_p, do_sample=True)
    
    response = processor.decode(output_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
    tool_calls = extract_tool_calls(response, tool_registry.get_tool_names())
    
    conversation.append({"role": "assistant", "content": response})
    
    if not tool_calls:
        return conversation
    
    # Multi-turn loop
    turn_count = 1
    while turn_count < MAX_TURNS and tool_calls:
        # Execute tools
        tool_results = []
        for tc in tool_calls:
            result = tool_registry.call_tool(tc["name"], tc["arguments"])
            tool_results.append(f"Tool: {tc['name']}\nResult: {result}")
        
        # Next turn
        turn_count += 1
        follow_up = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": conversation[0]["content"]},
            {"role": "user", "content": "\n\n".join(tool_results)}
        ]
        
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
        prompt = tokenizer.apply_chat_template(follow_up, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.inference_mode():
            output_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                       temperature=Temperature, top_p=Top_p, do_sample=True)
        
        response = tokenizer.decode(output_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        tool_calls = extract_tool_calls(response, tool_registry.get_tool_names())
        
        conversation.append({"role": "user", "content": "\n\n".join(tool_results)})
        conversation.append({"role": "assistant", "content": response})
        
        if not tool_calls:
            break
    
    return conversation

# ============= MAIN Inference Loop=============
if __name__ == "__main__":
    processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = Gemma3ForConditionalGeneration.from_pretrained(
        MODEL_PATH, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True
    )
    model.eval()
    
    tool_registry = ToolRegistry(TOOLS_CONFIG_PATH, ENABLED_TOOLS)
    df = pd.read_parquet(DATASET_PATH)
    
    def get_question(idx):
        prompt_data = df.loc[idx, 'prompt']
        parts = []
        for msg in prompt_data:
            if msg.get('role') in ['system', 'user']:
                parts.append(msg.get('content', ''))
        return '\n'.join(parts).strip()
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as fout:
        for idx in tqdm(range(len(df))):
            try:
                row = df.iloc[idx]
                img = decode_image(row["images"])
                question = get_question(idx)
                gts = row.get("extra_info", {}).get("answer", "")
                
                conversation = run_agent(img, question, tool_registry)
                
                result = {
                    "image_link": str(row["image_link"]),
                    "conversation": conversation,
                    "gts": str(gts)
                }
                
                fout.write(json.dumps(result, ensure_ascii=False) + "\n")
                fout.flush()
                
            except Exception as e:
                print(f"Error at {idx}: {e}")
                continue
    
    print("Done")