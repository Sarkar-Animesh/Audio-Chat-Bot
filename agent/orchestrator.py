import asyncio
from fastapi import WebSocket
from typing import AsyncGenerator, Dict, Any, Optional
from utils.logger import logger
from agent.stt import STTService, MockSTTService
from agent.llm import LLMService, MockLLMService
from agent.tts import TTSService, MockTTSService, EdgeTTSService
from agent.tools import registry
from agent.transport import WebSocketTransport, TransportFrame, FrameType

class AgentSession:
    def __init__(self, websocket: WebSocket, llm_service: Optional[LLMService] = None):
        self.transport = WebSocketTransport(websocket)
        self.stt = MockSTTService()
        self.llm = llm_service or MockLLMService()
        self.tts = EdgeTTSService() # Use EdgeTTS for real audio
        self.audio_queue = asyncio.Queue()
        self.transcript_queue = asyncio.Queue() # Unified input queue
        self.is_running = True

    async def start(self):
        """Start the processing pipeline."""
        logger.info("Starting agent session pipeline")
        
        # We run the pipeline components as concurrent tasks
        producer = asyncio.create_task(self._handle_incoming_websocket())
        stt_processor = asyncio.create_task(self._run_stt_processor())
        consumer = asyncio.create_task(self._process_pipeline())
        
        try:
            await asyncio.gather(producer, stt_processor, consumer)
        except Exception as e:
            logger.error(f"Session error: {e}")
        finally:
            self.is_running = False

    async def _handle_incoming_websocket(self):
        """Read from WebSocket and put into audio or transcript queue."""
        try:
            while self.is_running:
                frame = await self.transport.receive()
                
                if frame.type == FrameType.AUDIO:
                    await self.audio_queue.put(frame.payload)
                elif frame.type == FrameType.TEXT:
                    # Inject text directly into the transcript queue
                    # This comes from Client-Side STT or Text Input
                    if isinstance(frame.payload, str) and frame.payload.strip():
                        await self.transcript_queue.put(frame.payload)
                elif frame.type == FrameType.CONTROL:
                    pass
                    
        except Exception as e:
            logger.error(f"WebSocket receive error: {e}")
            self.is_running = False

    async def _audio_stream_generator(self) -> AsyncGenerator[bytes, None]:
        """Yields audio chunks from the queue."""
        while self.is_running:
            chunk = await self.audio_queue.get()
            if chunk is None: break
            yield chunk

    async def _run_stt_processor(self):
        """Consumes audio stream, runs STT, and puts text into transcript queue."""
        # 1. STT: Audio -> Text Stream
        try:
            text_stream = self.stt.process_audio(self._audio_stream_generator())
            async for transcript in text_stream:
                if transcript and transcript.strip():
                    await self.transcript_queue.put(transcript)
        except Exception as e:
            logger.error(f"STT Processor error: {e}")

    async def _process_pipeline(self):
        """Orchestrate Transcript -> LLM -> TTS with Buffering."""
        
        buffer = []
        BUFFER_TIMEOUT = 3.0 # Wait 3.0 seconds for more speech
        
        while self.is_running:
            try:
                # 1. Get first item (blocks until something arrives)
                if not buffer:
                    transcript = await self.transcript_queue.get()
                    buffer.append(transcript)
                
                # 2. Try to get more items with timeout to debounce/accumulate
                try:
                    while True:
                        # Wait for more input
                        transcript = await asyncio.wait_for(self.transcript_queue.get(), timeout=BUFFER_TIMEOUT)
                        buffer.append(transcript)
                except asyncio.TimeoutError:
                    # Timeout reached, time to process the buffer
                    pass
                
                # 3. Construct full prompt
                full_transcript = " ".join(buffer)
                buffer = [] # Clear buffer
                
                if not full_transcript.strip():
                    continue

                logger.info(f"Processing full transcript: {full_transcript}")
                
                # Send command to stop client STT
                await self.transport.send(TransportFrame(
                    type=FrameType.CONTROL, 
                    payload={"command": "stop_listening"}
                ))
                
                # Send transcript confirmation to UI
                await self.transport.send(TransportFrame(
                    type=FrameType.TEXT, 
                    payload=full_transcript, 
                    meta={"source": "user"}
                ))
                
                # 4. LLM: Text -> Response Stream
                messages = [{"role": "user", "content": full_transcript}]
                llm_response_stream = self.llm.generate_response(messages, tools=registry)
                
                # Queue for TTS
                tts_text_queue = asyncio.Queue()
                
                # Task to feed TTS
                async def feed_tts():
                    async def queue_gen():
                        while True:
                            t = await tts_text_queue.get()
                            if t is None: break
                            yield t
                    
                    audio_stream = self.tts.generate_audio(queue_gen())
                    async for audio_chunk in audio_stream:
                        # Send audio back to client
                        await self.transport.send(TransportFrame(
                            type=FrameType.AUDIO,
                            payload=audio_chunk
                        ))

                tts_task = asyncio.create_task(feed_tts())
                
                # Process LLM Stream
                async for token in llm_response_stream:
                    if isinstance(token, dict):
                        # It's a visualization or structured data
                        await self.transport.send(TransportFrame(
                            type=FrameType.JSON,
                            payload=token,
                            meta={"type": "visualization"}
                        ))
                        continue

                    # Send text token to UI
                    await self.transport.send(TransportFrame(
                        type=FrameType.TEXT,
                        payload=token,
                        meta={"source": "agent"}
                    ))
                    
                    # Send to TTS
                    await tts_text_queue.put(token)
                
                # Signal TTS end
                await tts_text_queue.put(None)
                await tts_task
                
                # Send command to restart client STT
                await self.transport.send(TransportFrame(
                    type=FrameType.CONTROL, 
                    payload={"command": "start_listening"}
                ))
            
            except Exception as e:
                logger.error(f"Pipeline processing error: {e}")
