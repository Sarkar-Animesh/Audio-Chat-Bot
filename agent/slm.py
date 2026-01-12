import asyncio
import torch
import re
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
            # Weather
            if "weather" in last_message.lower():
                yield "Checking weather... "
                result = await tools.execute("get_weather", {"location": "New York"})
                yield f"I found out that: {result}"
                return

            # Visualization
            if "chart" in last_message.lower() or "sales" in last_message.lower():
                yield "Generating chart... "
                chart_data = await tools.execute("create_sales_chart", {"description": "Sales Data"})
                yield chart_data
                yield "Here is the sales chart you requested."
                return

            # File System: Create Folder
            # Matches: "create folder X", "create directory X", "make folder X"
            create_match = re.search(r"(?:create|make)\s+(?:a\s+)?(?:new\s+)?(?:folder|directory)\s+(?:named\s+|called\s+|at\s+)?(.+)", last_message, re.IGNORECASE)
            if create_match:
                path = create_match.group(1).strip().rstrip('.!?')
                yield f"Creating folder '{path}'... "
                result = await tools.execute("create_directory", {"path": path})
                yield result
                return

            # File System: Delete Folder
            # Matches: "delete folder X", "remove directory X"
            delete_match = re.search(r"(?:delete|remove)\s+(?:the\s+)?(?:folder|directory)\s+(?:named\s+|called\s+|at\s+)?(.+)", last_message, re.IGNORECASE)
            if delete_match:
                path = delete_match.group(1).strip().rstrip('.!?')
                yield f"Deleting folder '{path}'... "
                result = await tools.execute("delete_directory", {"path": path})
                yield result
                return

            # Research & Analysis
            # Matches: "research (on) X", "analyze X", "analysis of X"
            if "research" in last_message.lower() or "analyze" in last_message.lower() or "analysis" in last_message.lower():
                yield "Initiating research protocol... Opening relevant sources..."
                
                # Extract topic
                topic = last_message
                for phrase in ["do a research on", "research on", "research", "analyze", "analysis of", "give me a detailed analysis of", "find information about"]:
                    topic = re.sub(phrase, "", topic, flags=re.IGNORECASE)
                topic = topic.strip().rstrip('.!?')
                
                if not topic or len(topic) < 2:
                    topic = last_message # Fallback
                
                yield f"Gathering information on '{topic}'..."
                research_data = await tools.execute("perform_research", {"topic": topic})
                
                # Modify the last message to include the research context
                # This ensures the model uses it to answer the original query
                messages[-1]["content"] = f"{last_message}\n\n[System Injected Research Data]:\n{research_data}\n\nInstructions: Provide a detailed analysis based strictly on the above data. You MUST cite the source URL for every key point."
                
                # Continue to standard generation below (do NOT return)
                pass

            # Browser: Open Website
            # Matches: "open browser X", "open website X", "go to X", "browse to X"
            browser_match = re.search(r"(?:open|browse|go to)\s+(?:browser|website|site|url|link)?\s*(.+)", last_message, re.IGNORECASE)
            if browser_match:
                target = browser_match.group(1).strip().rstrip('.!?')
                # Filter out generic commands if no URL is present (e.g. just "open browser")
                if target.lower() not in ["browser", "website", "internet"]:
                    yield f"Opening {target}... "
                    result = await tools.execute("open_browser", {"url": target})
                    yield result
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
