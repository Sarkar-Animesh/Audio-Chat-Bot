import asyncio
from abc import ABC, abstractmethod
from typing import AsyncGenerator, List, Dict, Any, Optional, Union
from utils.logger import logger
from agent.tools import ToolRegistry

class LLMService(ABC):
    @abstractmethod
    async def generate_response(
        self, 
        messages: List[Dict[str, str]], 
        tools: Optional[ToolRegistry] = None
    ) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        """Generate response from LLM, potentially handling tool calls."""
        pass

class MockLLMService(LLMService):
    async def generate_response(
        self, 
        messages: List[Dict[str, str]], 
        tools: Optional[ToolRegistry] = None
    ) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        logger.info("Mock LLM generating response")
        last_message = messages[-1]["content"]
        
        # Simulate tool usage trigger
        if "weather" in last_message.lower() and tools:
            yield "Checking weather... "
            result = await tools.execute("get_weather", {"location": "New York"})
            yield f"I found out that: {result}"
            return

        # Simulate chart generation trigger
        if "chart" in last_message.lower() and tools:
            yield "Generating chart... "
            # Execute tool
            chart_data = await tools.execute("create_sales_chart", {"description": "Monthly Sales"})
            # Yield structured data directly
            yield chart_data
            yield "Here is the sales chart you requested."
            return

        # Standard response
        response_text = f"I received your message: {last_message}. How can I help further?"
        words = response_text.split()
        
        for word in words:
            await asyncio.sleep(0.05)
            yield word + " "
