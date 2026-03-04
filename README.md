# 📋 BrieflyAI: On-Device Meeting Minutes Generator

A high-performance, local-first application that transforms meeting recordings into structured, professional Markdown minutes. This project demonstrates orchestrating a multi-stage Generative AI pipeline (STT + LLM) optimized for consumer-grade hardware.

## 🚀 Key Features
- **Local In-Browser Transcription:** Utilizes OpenAI's `Whisper-Large-V3-Turbo` for high-accuracy, near-instant speech-to-text.
- **Quantized LLM Inference:** Employs `Qwen2.5-1.5B-Instruct` via 4-bit quantization (BitsAndBytes) to fit within **4GB VRAM** limits.
- **Dynamic Streaming UI:** Built with Gradio, featuring real-time token streaming and an interruptible processing state.
- **Privacy Centric:** No data leaves your machine. All processing happens locally on your GPU.

## 🛠️ Technical Stack
- **Language:** Python 3.10+
- **Orchestration:** `Transformers` & `Accelerate`
- **Quantization:** `BitsAndBytes` (NF4)
- **Interface:** `Gradio`
- **Hardware Target:** Optimized for NVIDIA GTX 1050 Ti (4GB) and above.

## 🧠 Technical Challenges & Optimizations

Building a production-ready GenAI pipeline on a **4GB GTX 1050 Ti** presented significant memory bottlenecks. Below is how these were addressed:

### 1. The 4GB VRAM "Glass Ceiling"
Standard execution of Whisper Large and a 7B LLM simultaneously exceeds 12GB of VRAM. 
- **Solution:** Implemented **Serial Execution with Aggressive Cache Clearing**. By using `torch.cuda.empty_cache()` and manual garbage collection between the STT and LLM phases, the application "handshakes" the VRAM, ensuring only one model is resident in memory at peak times.

### 2. BitsAndBytes on Windows
Running 4-bit quantization on Windows often leads to DLL entry point errors.
- **Solution:** Anchored the environment to a specific **CUDA 12.1 build of PyTorch** and utilized `bnb_4bit_compute_dtype=torch.float16`. This configuration ensures stable 4-bit weights on Pascal architecture cards.

### 3. Non-Blocking UI during Long-Running Tasks
Transcription for long meetings can block the main thread, making the UI feel frozen.
- **Solution:** Developed a **Threaded Generator Pattern**. LLM inference runs in a background thread using a `TextIteratorStreamer`, allowing the Gradio frontend to "yield" partial results without blocking.

### 4. Logic Signal Interruption
Canceling a GPU-bound process is difficult as Python cannot easily kill threads without leaving "zombie" VRAM allocations.
- **Solution:** Integrated a thread-safe `threading.Event()` signal. The generator loop checks this flag at every token interval; if an interrupt is detected, it breaks gracefully and clears GPU buffers.

## 🔧 Installation

1. **Clone the Repository:**
   ```bash
   git clone [https://github.com/yourusername/genai-mom.git](https://github.com/yourusername/genai-mom.git)
   cd genai-mom
   ```
   
2. **Setup Environment:**
    ```bash
    python -m venv venv 
    .\venv\Scripts\activate
    pip install torch torchvision torchaudio --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)
    pip install -r requirements.txt
    ```

3. **Environment Variables:**

    Create a .env file:
    ```text
    HF_TOKEN=your_huggingface_token_here
    ```

📈 Usage

- Run the application: 
    ```bash
    python main.py
     ```
- Upload: Drop an .mp3 or .wav file into the Gradio interface.
- Start: Click the ▶️ Start button.
- Monitor: Watch the AI generate a summary, discussion points, and action items in real-time. Use the ⏹️ Stop button to interrupt processing at any time.