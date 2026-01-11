import json
from enum import Enum
from typing import Any, Dict, Optional, Union
from fastapi import WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from utils.logger import logger

class FrameType(str, Enum):
    AUDIO = "audio"
    TEXT = "text"
    CONTROL = "control"
    JSON = "json"
    IMAGE = "image"

class TransportFrame(BaseModel):
    type: FrameType
    payload: Union[str, bytes, Dict[str, Any]]
    meta: Optional[Dict[str, Any]] = None

    class Config:
        arbitrary_types_allowed = True

class WebSocketTransport:
    def __init__(self, websocket: WebSocket):
        self.websocket = websocket

    async def send(self, frame: TransportFrame):
        """Send a structured frame to the client."""
        try:
            if frame.type == FrameType.AUDIO:
                # For audio, we send raw bytes for efficiency, 
                # potentially prefixed or just relying on client to know context.
                # Here we assume raw bytes are audio.
                if isinstance(frame.payload, bytes):
                    await self.websocket.send_bytes(frame.payload)
                else:
                    logger.error("Audio frame payload must be bytes")
            else:
                # Text/JSON/Control/Image frames are sent as JSON text
                message = {
                    "type": frame.type.value,
                    "payload": frame.payload,
                    "meta": frame.meta or {}
                }
                await self.websocket.send_json(message)
        except Exception as e:
            logger.error(f"Transport send error: {e}")
            raise

    async def receive(self) -> TransportFrame:
        """Receive a frame from the client."""
        try:
            message = await self.websocket.receive()
            
            if "bytes" in message:
                return TransportFrame(
                    type=FrameType.AUDIO,
                    payload=message["bytes"]
                )
            elif "text" in message:
                try:
                    data = json.loads(message["text"])
                    return TransportFrame(
                        type=FrameType(data.get("type", "text")),
                        payload=data.get("payload"),
                        meta=data.get("meta")
                    )
                except json.JSONDecodeError:
                    # Fallback for raw text
                    return TransportFrame(
                        type=FrameType.TEXT,
                        payload=message["text"]
                    )
            
            raise ValueError("Unknown message format")
            
        except WebSocketDisconnect:
            raise
        except Exception as e:
            logger.error(f"Transport receive error: {e}")
            raise
