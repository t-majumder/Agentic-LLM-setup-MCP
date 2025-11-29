import re
import json

# Tool call extractor Logic
def extract_tool_calls(response, available_tools):
    tool_calls = []
    tool_call_pattern = r'<tool_call>\s*(\{.*?\})\s*</tool_call>'
    matches = re.finditer(tool_call_pattern, response, re.DOTALL)
    
    for match in matches:
        try:
            tool_json = json.loads(match.group(1))
            tool_name = tool_json.get("name", "")
            if tool_name in available_tools:
                tool_calls.append({
                    "name": tool_name,
                    "arguments": tool_json.get("arguments", {})
                })
        except json.JSONDecodeError:
            continue
    
    if tool_calls:
        return tool_calls
    
    for tool_name in available_tools:
        if tool_name in response:
            url_match = re.search(r'"image_url":\s*"([^"]+)"', response)
            if url_match:
                tool_calls.append({
                    "name": tool_name,
                    "arguments": {"image_url": url_match.group(1)}
                })
                break 
    
    return tool_calls
