import os
import yaml
import requests
import json

class ToolRegistry:
    def __init__(self, config_path, enabled_tools=None):
        self.config_path = config_path
        self.enabled_tools = set(enabled_tools) if enabled_tools else set()
        self.tools = {}
        self.load_tools()
    
    def load_tools(self):
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(
                f"Tools config file not found: {self.config_path}\n"
                f"Please create tools_config.yaml in the same directory."
            )
        
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        if not config or 'tools' not in config:
            raise ValueError("Invalid tools_config.yaml format. Must contain 'tools' section.")
        
        for tool_name, tool_config in config['tools'].items():
            if not self.enabled_tools or tool_name in self.enabled_tools:
                self.tools[tool_name] = tool_config
                print(f"✅ Loaded tool: {tool_name}")
        
        if not self.tools:
            print("No tools loaded. Check ENABLED_TOOLS list.")
    
    def get_tool_names(self):
        return list(self.tools.keys())
    
    def get_tool_config(self, tool_name):
        return self.tools.get(tool_name)
    
    def call_tool(self, tool_name, arguments):
        if tool_name not in self.tools:
            return f"Error: Tool '{tool_name}' not found"
        
        tool_config = self.tools[tool_name]
        
        try:
            # Get API details
            api_url = tool_config['api_url']
            method = tool_config.get('method', 'POST').upper()
            timeout = tool_config.get('timeout', 30)
            
            # Validate arguments
            validated_args = self._validate_arguments(tool_name, arguments)
            
            # Make API call
            if method == 'POST':
                response = requests.post(
                    api_url,
                    headers={"Content-Type": "application/json"},
                    json=validated_args,
                    timeout=timeout
                )
            elif method == 'GET':
                response = requests.get(
                    api_url,
                    params=validated_args,
                    timeout=timeout
                )
            else:
                return f"Error: Unsupported HTTP method '{method}'"
            
            # Parse response
            if response.status_code == 200:
                data = response.json()
                return json.dumps(data, ensure_ascii=False)
            else:
                return f"Error: HTTP {response.status_code} - {response.text[:200]}"
        
        except requests.exceptions.Timeout:
            return f"Error: Request timeout after {timeout}s"
        except requests.exceptions.RequestException as e:
            return f"Error: Request failed - {str(e)}"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _validate_arguments(self, tool_name, arguments):
        """Validate and add default values for parameters"""
        tool_config = self.tools[tool_name]
        param_specs = tool_config.get('parameters', {})
        validated = {}
        
        for param_name, param_spec in param_specs.items():
            if param_name in arguments:
                validated[param_name] = arguments[param_name]
            elif param_spec.get('required', False):
                raise ValueError(f"Missing required parameter '{param_name}' for '{tool_name}'")
            elif 'default' in param_spec:
                validated[param_name] = param_spec['default']
        
        return validated
    
    def get_tool_descriptions(self):
        """Get formatted tool descriptions for LLM"""
        descriptions = []
        for tool_name, config in self.tools.items():
            desc = f"- {tool_name}: {config.get('description', 'No description')}"
            params = config.get('parameters', {})
            param_list = ", ".join([
                f"{p}({s.get('type', 'any')})"
                for p, s in params.items() if s.get('required', False)
            ])
            if param_list:
                desc += f" [Required params: {param_list}]"
            descriptions.append(desc)
        return "\n".join(descriptions)