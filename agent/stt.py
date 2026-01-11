import asyncio
from abc import ABC, abstractmethod
from typing import AsyncGenerator
from utils.logger import logger

class STTService(ABC):
    @abstractmethod
    async def process_audio(self, audio_stream: AsyncGenerator[bytes, None]) -> AsyncGenerator[str, None]:
        """Process audio stream and yield text segments."""
        pass

class MockSTTService(STTService):
    async def process_audio(self, audio_stream: AsyncGenerator[bytes, None]) -> AsyncGenerator[str, None]:
        logger.info("Mock STT Service started (Passive Mode)")
        try:
            async for chunk in audio_stream:
                # In Passive Mode, we just consume the audio to keep the stream alive
                # We do NOT yield fake text, relying on Client-Side STT instead.
                if len(chunk) > 0:
                    # Just simulate processing but yield nothing
                    await asyncio.sleep(0.01) 
                    pass
        except Exception as e:
            logger.error(f"STT Error: {e}")
