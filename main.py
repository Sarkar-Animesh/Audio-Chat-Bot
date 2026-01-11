import asyncio
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from utils.logger import logger
import uvicorn
import os
from contextlib import asynccontextmanager

# Import SLM and Orchestrator
from agent.slm import LocalSLMService
from agent.orchestrator import AgentSession

# Global service instance
llm_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_service
    logger.info("Initializing SLM Service (Model Loading)...")
    try:
        # Initialize singleton LLM service
        # This will download/load the model
        llm_service = LocalSLMService() 
        logger.info("SLM Service initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize SLM: {e}")
        # llm_service remains None, AgentSession will fallback to MockLLMService
    yield
    logger.info("Shutting down SLM Service...")

app = FastAPI(title="Multi-Modal Agent Pipeline", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
async def root():
    return {"message": "Multi-Modal Agent Pipeline is running"}

@app.get("/client", response_class=HTMLResponse)
async def client():
    file_path = os.path.join(os.path.dirname(__file__), "client.html")
    with open(file_path, "r") as f:
        return f.read()

@app.websocket("/ws/agent")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("New WebSocket connection established")
    
    # Pass global llm_service
    session = AgentSession(websocket, llm_service=llm_service)
    await session.start()

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False) # Reload false to avoid reloading model
