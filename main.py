import os
import torch
from threading import Thread, Event
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TextIteratorStreamer,
    pipeline
)
import gradio as gr

load_dotenv()
stop_event = Event()

# Authentication
hf_token = os.getenv('HF_TOKEN')
if hf_token:
    login(token=hf_token)

# Models - Using 1.5B to fit in 4GB VRAM alongside Whisper
GENAI_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
STT_MODEL_NAME = "openai/whisper-large-v3-turbo"

# 1. Load Whisper (STT) - We use float16 to save memory
print("Loading Whisper...")
audio_pipeline = pipeline(
    "automatic-speech-recognition",
    model=STT_MODEL_NAME,
    dtype=torch.float16,
    device="cuda" if torch.cuda.is_available() else "cpu",
    return_timestamps=True
)

# 2. Load LLM with 4-bit Quantization
print("Loading LLM...")
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(GENAI_MODEL_NAME)
genai_model = AutoModelForCausalLM.from_pretrained(
    GENAI_MODEL_NAME,
    quantization_config=quant_config,
    device_map="auto"
)

# System message and user massage
system_message = """
You produce minutes of meetings from transcripts, with summary, key discussion points,
takeaways and action items with owners, in markdown format without code blocks.
"""

user_prompt = """
Below is an extract transcript of a meeting.
Please write minutes in markdown without code blocks, including:
- a summary with attendees, location and date
- discussion points
- takeaways
- action items with owners

Transcription:
{}
"""


def process_audio(file_path):
    if not file_path:
        yield "Please upload a file."
        return
        
    # Reset the stop signal for a new run
    stop_event.clear()
    
    # Change button to Cancel state immediately
    yield "### 🎙️ Transcribing...", gr.update(value="⏹️ Cancel", variant="stop")

    # Clear cache before heavy lift
    torch.cuda.empty_cache()

    result = audio_pipeline(file_path, generate_kwargs={"language": "english"})
    transcription = result["text"]

    yield "### 📝 Generating Minutes...", gr.update()

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt.format(transcription)}
    ]

    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(genai_model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(
        **input_ids,
        streamer=streamer,
        max_new_tokens=2048,
        temperature=0.7
    )

    thread = Thread(target=genai_model.generate, kwargs=generation_kwargs)
    thread.start()

    full_mom = ""
    for new_text in streamer:
        
        if stop_event.is_set():
            yield  full_mom+ "\n### ⏹️ Processing Interrupted by User.", gr.update()
            torch.cuda.empty_cache() # Clear VRAM
            return # Exit the function immediately
        
        full_mom += new_text
        yield full_mom, gr.update()
        
    yield f"\n### ✅ Task Completed", gr.update(value="▶️ Start", variant="primary")
        
        
def interrupt_processing():
    stop_event.set()
    return "Interrupting... please wait."
    
    
def handle_button(current_label, file_path):
    # Logic to decide whether to Start or Cancel
    if current_label == "▶️ Start":
        # This will trigger the process_audio function via the event
        return gr.update() 
    else:
        # This triggers the interrupt
        stop_event.set()
        torch.cuda.empty_cache()
        return gr.update(value="▶️ Start", variant="primary")


# --- UI Setup ---
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 📋 AI Minutes of Meeting")
    
    audio_input = gr.Audio(label="Upload MP3", type="filepath")
    
    # Single Dynamic Button
    action_btn = gr.Button("▶️ Start", variant="primary")
    
    output_display = gr.Markdown("Waiting for audio...")

    # Event handling
    # We use a stateful approach where the button click triggers different paths
    click_event = action_btn.click(
        fn=process_audio, 
        inputs=[audio_input], 
        outputs=[output_display, action_btn]
    )

    # If the user clicks the button while it says "Cancel", we stop the event
    action_btn.click(
        fn=handle_button, 
        inputs=[action_btn, audio_input], 
        outputs=[action_btn],
        cancels=[click_event]
    )

if __name__ == "__main__":
    demo.launch(share=False)
