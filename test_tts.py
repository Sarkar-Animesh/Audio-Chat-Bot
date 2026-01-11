import asyncio
import edge_tts

async def test_tts():
    text = "Hello, this is a test of the edge text to speech system."
    voice = "en-US-AriaNeural"
    communicate = edge_tts.Communicate(text, voice)
    
    print(f"Synthesizing: {text}")
    
    full_audio = b""
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            full_audio += chunk["data"]
            
    print(f"Generated {len(full_audio)} bytes of audio.")
    
    with open("test_audio.mp3", "wb") as f:
        f.write(full_audio)
    print("Saved to test_audio.mp3")

if __name__ == "__main__":
    asyncio.run(test_tts())
