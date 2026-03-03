import os
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, TextIteratorStreamer, pipeline
import gradio as gr
import torch
from threading import Thread

load_dotenv()

hf_token = os.getenv('HF_TOKEN')

if hf_token:
    login(token=hf_token, add_to_git_credential=True)
else:
    print("HF_TOKEN not found in .env file!")

GENAI_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"
STT_MODEL_NAME = "openai/whisper-large-v3-turbo"

# Quantization
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4"
)

# Download tbe models form huggingface
audio_pipeline = pipeline("automatic-speech-recognition", model=STT_MODEL_NAME,
                          dtype=torch.float16,
                          device="cuda",
                          return_timestamps=True,
                          language='en')
tokenizer = AutoTokenizer.from_pretrained(GENAI_MODEL_NAME)
tokenizer.pad_token = tokenizer.eos_token
genai_model = AutoModelForCausalLM.from_pretrained(GENAI_MODEL_NAME,
                                             device_map="cuda",
                                             quantization_config=quant_config)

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
    if file_path is None:
        yield "No file received."

    # This shows you the temporary path on the Colab server
    filename = os.path.basename(file_path)

    yield "### 🎙️ Transcribing Audio...\n*Please wait, converting speech to text (this may take a minute)*"
    result = audio_pipeline(file_path)
    transcription = result["text"]

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_prompt.format(transcription)}]

    input_ids = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(genai_model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    generation_kwargs = dict(input_ids=input_ids, streamer=streamer, temperature=0.7, do_sample=True)
    # Run generation in background thread
    thread = Thread(target=genai_model.generate, kwargs=generation_kwargs)
    thread.start()

    yield "### 📝 Generating Minutes...\n"

    full_mom = ""
    for new_text in streamer:
        full_mom += new_text
        # We yield the formatted markdown live
        yield f"### ✅ Final Minutes of Meeting\n\n{full_mom}"



if __name__ == "__main__":
    with gr.Blocks() as demo:
        gr.Markdown("### Upload an MP3 from your device")

        # 'sources=["upload"]' forces the user to pick a file from their device
        audio_input = gr.Audio(
            label="Select MP3 File",
            type="filepath",
            sources=["upload"]
        )

        submit_btn = gr.Button("Process")
        output_text = gr.Textbox(label="Meetings minutes")

        submit_btn.click(fn=process_audio, inputs=audio_input, outputs=output_text)

    demo.launch(debug=False, share=True)

if __name__=="__main__":
    demo.launch(share=False, debug=True)
