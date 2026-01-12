import asyncio
import io
import wave
import struct
import re
from abc import ABC, abstractmethod
from typing import AsyncGenerator
from utils.logger import logger

# Import edge_tts
try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False
    logger.warning("edge_tts not found. Install with: pip install edge-tts")

class TTSService(ABC):
    @abstractmethod
    async def generate_audio(self, text_stream: AsyncGenerator[str, None]) -> AsyncGenerator[bytes, None]:
        """Process text stream and yield audio chunks."""
        pass

class MockTTSService(TTSService):
    def _create_wav_chunk(self, duration_sec: float = 0.5, sample_rate: int = 44100) -> bytes:
        """Generates a valid WAV file in memory with silence."""
        buffer = io.BytesIO()
        with wave.open(buffer, 'wb') as wav_file:
            wav_file.setnchannels(1)  # Mono
            wav_file.setsampwidth(2)  # 2 bytes per sample (16-bit PCM)
            wav_file.setframerate(sample_rate)
            
            # Generate silence
            num_samples = int(duration_sec * sample_rate)
            data = struct.pack('<' + ('h' * num_samples), *[0] * num_samples)
            wav_file.writeframes(data)
            
        return buffer.getvalue()

    async def generate_audio(self, text_stream: AsyncGenerator[str, None]) -> AsyncGenerator[bytes, None]:
        logger.info("Mock TTS Service started")
        try:
            async for text in text_stream:
                # Simulate generation latency
                await asyncio.sleep(0.1)
                yield self._create_wav_chunk(duration_sec=0.2)
        except Exception as e:
            logger.error(f"TTS Error: {e}")

class EdgeTTSService(TTSService):
    def __init__(self, voice: str = "en-US-AriaNeural"):
        self.voice = voice

    async def generate_audio(self, text_stream: AsyncGenerator[str, None]) -> AsyncGenerator[bytes, None]:
        if not HAS_EDGE_TTS:
            logger.error("Edge TTS not installed. Falling back to Mock.")
            mock = MockTTSService()
            async for chunk in mock.generate_audio(text_stream):
                yield chunk
            return

        buffer = ""
        # Simple sentence splitter regex (splitting on . ? ! followed by space or end of string)
        sentence_end_regex = re.compile(r'(?<=[.!?])\s+')

        try:
            async for token in text_stream:
                if not token: continue
                
                buffer += token
                
                # Check if we have a full sentence or substantial pause
                # We split by sentence boundaries
                sentences = sentence_end_regex.split(buffer)
                
                # If we have more than one part, it means we found a separator
                # The last part is the incomplete sentence to keep in buffer
                if len(sentences) > 1:
                    to_speak = sentences[:-1]
                    buffer = sentences[-1]
                    
                    for sentence in to_speak:
                        if sentence.strip():
                            async for chunk in self._synthesize(sentence):
                                yield chunk
            
            # Flush remaining buffer
            if buffer.strip():
                async for chunk in self._synthesize(buffer):
                    yield chunk

        except Exception as e:
            logger.error(f"EdgeTTS Error: {e}")

    async def _synthesize(self, text: str) -> AsyncGenerator[bytes, None]:
        """Synthesize a single text chunk/sentence using edge-tts."""
        logger.info(f"Synthesizing audio for: {text[:50]}...")
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                communicate = edge_tts.Communicate(text, self.voice)
                
                # Accumulate all audio bytes for this sentence/chunk
                # Browsers often fail to decode partial MP3 frames via decodeAudioData
                full_audio = b""
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        full_audio += chunk["data"]
                
                if full_audio:
                    yield full_audio
                return # Success, exit retry loop

            except Exception as e:
                logger.warning(f"Synthesis attempt {attempt + 1}/{max_retries} failed for '{text[:20]}...': {e}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(1 * (attempt + 1)) # Backoff: 1s, 2s
                else:
                    logger.error(f"All synthesis attempts failed for '{text}': {e}")
