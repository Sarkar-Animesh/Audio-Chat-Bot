# Multi-Modal AI Agent

A real-time, local, multi-modal AI agent capable of voice interaction, tool use, and data visualization. This project demonstrates a full-duplex pipeline integrating Speech-to-Text (STT), Small Language Models (SLM), Text-to-Speech (TTS), and dynamic UI rendering.

## 🌟 Features

*   **Real-time Voice Interaction**: Talk to the agent naturally using your microphone.
*   **Local Intelligence**: Powered by **HuggingFaceTB/SmolLM-360M-Instruct**, running entirely locally for privacy and speed.
*   **High-Quality Audio**: Uses **Microsoft Edge TTS** for natural-sounding voice output.
*   **Multi-Modal Output**:
    *   **Voice**: Spoken responses with improved stability and error recovery.
    *   **Text**: Streaming text chat.
    *   **Visuals**: Dynamic charts (e.g., Sales Data) and images generated on demand.
*   **Smart Orchestration**:
    *   **Turn-Taking**: Automatically pauses listening while speaking to prevent interruptions.
    *   **Buffering**: Intelligently waits for you to finish your sentence (3-second buffer).
    *   **Tools**: Equipped with tools for checking weather, generating charts, researching topics, and managing files.
*   **Advanced Capabilities**:
    *   **Research Agent**: Can search the web, open tabs, and scrape content to provide detailed analysis with citations.
    *   **File System Control**: Create and delete folders via voice commands.
    *   **Browser Control**: Open specific websites on demand.
*   **Modern Frontend**: Clean web interface with real-time streaming, audio visualization, and mute controls.

## 🏗️ Architecture

The system uses an asynchronous Python backend (FastAPI) and a WebSocket-based frontend.

1.  **Client (Browser)**:
    *   Captures audio using the **Web Speech API**.
    *   Sends text transcripts to the server via WebSocket.
    *   Renders streaming text and Chart.js visualizations.
    *   Plays back received audio chunks using the Web Audio API with a queuing system.
    *   **Mute Toggle**: Allows disabling agent audio output.
2.  **Server (Python)**:
    *   **Orchestrator**: Manages the flow of data.
    *   **SLM Service**: Runs the local LLM to generate responses and decide on tool calls.
    *   **TTS Service**: Converts text responses to audio using `edge-tts` with retry logic for reliability.
    *   **Tool Registry**: Executes Python functions (Weather, Charts, Research, Files, etc.) requested by the LLM.

## 🚀 Getting Started

### Prerequisites

*   Python 3.9+
*   CUDA-enabled GPU (Recommended for faster model inference, but runs on CPU)
*   A modern web browser (Chrome/Edge recommended for Web Speech API support)

### Installation

1.  **Clone the repository**:
    ```bash
    git clone <repository-url>
    cd multi_modal_agent
    ```

2.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    pip install torch transformers edge-tts duckduckgo-search requests beautifulsoup4
    ```

### Running the Agent

1.  **Start the Server**:
    ```bash
    python multi_modal_agent/main.py
    ```
    *Wait for the model to load (first run will download ~700MB).*

2.  **Access the Client**:
    Open your browser and navigate to:
    [http://localhost:8000/client](http://localhost:8000/client)

3.  **Interact**:
    *   Click **"Start Voice & Agent"**.
    *   Allow microphone permissions.
    *   Speak to the agent!
    *   *Try commands like:*
        *   "Hello, who are you?"
        *   "Research the history of artificial intelligence."
        *   "Create a folder named 'Project Alpha'."
        *   "Open google.com."
        *   "Show me the sales data for this month."

## 📂 Project Structure

```
multi_modal_agent/
├── agent/
│   ├── llm.py          # Abstract & Local LLM implementation
│   ├── orchestrator.py # Core pipeline logic (STT -> LLM -> TTS)
│   ├── slm.py          # Small Language Model service (SmolLM-360M)
│   ├── tools.py        # Tool definitions (Weather, etc.)
│   ├── transport.py    # WebSocket frame protocols
│   ├── tts.py          # Text-to-Speech service (EdgeTTS)
│   └── vision.py       # Visualization tools (Charts, Images)
├── utils/
│   └── logger.py       # Logging configuration
├── client.html         # Frontend interface
├── main.py             # FastAPI entry point
└── requirements.txt    # Project dependencies
```

## 🔧 Configuration

*   **Model**: The default model is `HuggingFaceTB/SmolLM-360M-Instruct`. You can change this in `agent/slm.py`.
*   **Voice**: The default TTS voice is `en-US-AriaNeural`. You can change this in `agent/tts.py`.
*   **Timeout**: Speech buffering timeout is set to 3.0 seconds in `agent/orchestrator.py`.

## 🤝 Contributing

Feel free to open issues or submit pull requests for new features, tools, or model integrations!
