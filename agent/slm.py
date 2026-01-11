import asyncio
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from typing import AsyncGenerator, List, Dict, Any, Optional, Union
from threading import Thread
from agent.llm import LLMService
from agent.tools import ToolRegistry
from utils.logger import logger

class LocalSLMService(LLMService):
    def __init__(self, model_id: str = "HuggingFaceTB/SmolLM-360M-Instruct"):
        self.model_id = model_id
        self.tokenizer = None
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()

    def _load_model(self):
        logger.info(f"Loading SLM model: {self.model_id} on {self.device}")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_id, 
                torch_dtype=torch.float32 if self.device == "cpu" else torch.float16,
                device_map=self.device
            )
            logger.info("SLM model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load SLM model: {e}")
            raise

    async def generate_response(
        self, 
        messages: List[Dict[str, str]], 
        tools: Optional[ToolRegistry] = None
    ) -> AsyncGenerator[Union[str, Dict[str, Any]], None]:
        
        last_message = messages[-1]["content"]
        
        # --- Heuristic Tool Calling (Preserving Demo Capabilities) ---
        if tools:
            if "weather" in last_message.lower():
                yield "Checking weather... "
                result = await tools.execute("get_weather", {"location": "New York"})
                yield f"I found out that: {result}"
                return

            if "chart" in last_message.lower() or "sales" in last_message.lower():
                yield "Generating chart... "
                chart_data = await tools.execute("create_sales_chart", {"description": "Sales Data"})
                yield chart_data
                yield "Here is the sales chart you requested."
                return
        # -------------------------------------------------------------

        # Real SLM Generation
        logger.info(f"SLM generating response for: {last_message}")
        
        try:
            # Format conversation
            text = self.tokenizer.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
            streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
            
            generation_kwargs = dict(
                **inputs, 
                streamer=streamer, 
                max_new_tokens=200, 
                do_sample=True, 
                temperature=0.7
            )
            
            thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
            thread.start()
            
            # Yield tokens
            for new_text in streamer:
                if new_text:
                    yield new_text
                    await asyncio.sleep(0) # Yield control
                    
        except Exception as e:
            logger.error(f"Error generating SLM response: {e}")
            yield "I'm sorry, I encountered an error generating a response."
