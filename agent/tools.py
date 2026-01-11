from typing import Callable, Any, Dict, List
import inspect
from pydantic import BaseModel

class Tool(BaseModel):
    name: str
    description: str
    func: Callable
    parameters: Dict[str, Any]

class ToolRegistry:
    def __init__(self):
        self.tools: Dict[str, Tool] = {}

    def register(self, func: Callable):
        """Decorator to register a function as a tool."""
        # This is a simplified parameter extraction. 
        # In production, use Pydantic or inspect for robust schema generation.
        name = func.__name__
        doc = func.__doc__ or "No description"
        sig = inspect.signature(func)
        
        # Basic schema generation for demonstration
        params = {
            "type": "object",
            "properties": {},
            "required": []
        }
        
        for param_name, param in sig.parameters.items():
            params["properties"][param_name] = {"type": "string"} # Simplified
            if param.default == inspect.Parameter.empty:
                params["required"].append(param_name)

        tool = Tool(
            name=name,
            description=doc,
            func=func,
            parameters=params
        )
        self.tools[name] = tool
        return func

    def get_tools_definition(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            }
            for t in self.tools.values()
        ]

    async def execute(self, name: str, arguments: Dict[str, Any]) -> Any:
        if name not in self.tools:
            raise ValueError(f"Tool {name} not found")
        
        tool = self.tools[name]
        if inspect.iscoroutinefunction(tool.func):
            return await tool.func(**arguments)
        else:
            return tool.func(**arguments)

registry = ToolRegistry()

from agent.vision import vision_service

# Example Tool
@registry.register
async def get_weather(location: str):
    """Get the current weather for a location."""
    # Simulate API call
    return f"The weather in {location} is sunny with 25°C."

@registry.register
async def create_sales_chart(description: str):
    """Create a sales chart visualization based on the description."""
    return await vision_service.generate_chart(description)

@registry.register
async def generate_image_asset(prompt: str):
    """Generate an image asset based on the prompt."""
    url = await vision_service.generate_image(prompt)
    return {"image_url": url}
