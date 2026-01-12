from typing import Callable, Any, Dict, List
import inspect
import os
import shutil
import webbrowser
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

@registry.register
async def create_directory(path: str):
    """Create a new directory at the specified path."""
    try:
        os.makedirs(path, exist_ok=True)
        return f"Successfully created directory: {path}"
    except Exception as e:
        return f"Failed to create directory {path}: {str(e)}"

@registry.register
async def delete_directory(path: str):
    """Delete a directory and its contents at the specified path."""
    try:
        if os.path.exists(path):
            shutil.rmtree(path)
            return f"Successfully deleted directory: {path}"
        else:
            return f"Directory not found: {path}"
    except Exception as e:
        return f"Failed to delete directory {path}: {str(e)}"

@registry.register
async def open_browser(url: str):
    """Open a website in the default web browser."""
    if not url.startswith(('http://', 'https://')):
        url = 'https://' + url
    
    try:
        webbrowser.open(url)
        return f"Opening {url}"
    except Exception as e:
        return f"Failed to open {url}: {str(e)}"

@registry.register
async def perform_research(topic: str):
    """
    Research a topic by searching the web, opening relevant pages,
    and extracting content for analysis.
    """
    # Import here to avoid global dependency issues if not installed
    try:
        from duckduckgo_search import DDGS
        import requests
        from bs4 import BeautifulSoup
        import asyncio
    except ImportError:
        return "Research dependencies not installed. Please install duckduckgo-search, requests, and beautifulsoup4."

    print(f"Researching topic: {topic}")
    
    results = []
    
    # Run search in a thread to avoid blocking
    def search():
        try:
            with DDGS() as ddgs:
                return list(ddgs.text(topic, max_results=3))
        except Exception as e:
            print(f"Search error: {e}")
            return []
            
    try:
        search_results = await asyncio.to_thread(search)
    except Exception as e:
        return f"Error performing search: {e}"

    analyzed_content = []
    if not search_results:
        return "No search results found."

    for result in search_results:
        title = result.get('title', 'No Title')
        url = result.get('href', '')
        snippet = result.get('body', '')
        
        if not url:
            continue
            
        # Open in browser for user visibility
        try:
            webbrowser.open(url)
        except:
            pass
            
        # Scrape content
        try:
            def fetch_url(u):
                headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'}
                resp = requests.get(u, headers=headers, timeout=5)
                resp.raise_for_status()
                return resp.text

            html = await asyncio.to_thread(fetch_url, url)
            soup = BeautifulSoup(html, 'html.parser')
            
            # Remove scripts and styles
            for script in soup(["script", "style"]):
                script.decompose()
                
            text = soup.get_text(separator=' ', strip=True)
            # Truncate text to avoid context overflow
            text = text[:1500] 
            
            analyzed_content.append(f"Source: {title} ({url})\nContent: {text}...\n")
            
        except Exception as e:
            # Fallback to snippet if scraping fails
            analyzed_content.append(f"Source: {title} ({url})\n(Scraping failed: {e})\nSnippet: {snippet}\n")

    return "\n---\n".join(analyzed_content)
