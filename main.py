import asyncio
import copy
import csv
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import json
import os
import subprocess
from urllib.parse import urlparse
import uuid
import edge_tts
import gradio as gr
import time
import langid
import soundfile as sf
import requests
from openai import OpenAI
import base64
import xxhash
import cv2
import mediapipe as mp
import numpy as np
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess
from upload_helper import upload_file_and_get_url


SENSEVOICE_MODEL_PATH = "iic/SenseVoiceSmall"
DASHSCOPE_API_KEY = "sk-b88541561c6f46e19c60efb6e44d3321"

prompt_state = {"prompt": None}
chat_messages = []
asr_model = AutoModel(model=SENSEVOICE_MODEL_PATH, trust_remote_code=False, disable_update=True)

@dataclass
class AppState:
    conversation: list = field(default_factory=list)
    stopped: bool = False
    model_outs: any = None
    
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode("utf-8")

def crop_and_resize_avatar(image_path, expand=1.4):
    image = cv2.imread(image_path)
    h, w, _ = image.shape

    mp_face_detection = mp.solutions.face_detection
    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5) as face_detection:
        results = face_detection.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if not results.detections:
            raise ValueError("No face detected.")

        bbox = results.detections[0].location_data.relative_bounding_box
        x = int(bbox.xmin * w)
        y = int(bbox.ymin * h)
        bw = int(bbox.width * w)
        bh = int(bbox.height * h)

        cx, cy = x + bw // 2, y + bh // 2
        new_w = int(bw * expand)
        new_h = int(bh * expand)
        x1 = max(0, cx - new_w // 2)
        y1 = max(0, cy - new_h // 2)
        x2 = min(w, cx + new_w // 2)
        y2 = min(h, cy + new_h // 2)
        cropped = image[y1:y2, x1:x2]

        avatar = letterbox_resize(cropped, 256, 256)
        output_path = f"{image_path}_avatar_256.jpg"
        cv2.imwrite(output_path, avatar)
        return output_path


def letterbox_resize(img, target_w, target_h):

    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    background = np.ones((target_h, target_w, 3), dtype=np.uint8) * 255
    top = (target_h - new_h) // 2
    left = (target_w - new_w) // 2
    background[top:top+new_h, left:left+new_w] = resized
    return background


def get_character_prompt(image_path):
    base64_image = encode_image(image_path)
    client = OpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    completion = client.chat.completions.create(
        model="qwen-vl-plus",
        messages=[
            {
    	    "role": "system",
            "content": "You are a helpful assistant."
            },
            {"role": "user", 
             "content": [
                {"type": "image_url", 
                 "image_url": {"url": f"data:image/png;base64,{base64_image}"}
                },
                {"type": "text", 
                 "text": (
                        "Based on the toy shown in the image, generate a character description suitable for voice interaction with a child. "
                        "The response must follow the format below exactly:\n\n"
                        "Name: [e.g., Woody]\n"
                        "Role: [e.g., a brave cowboy doll who tells stories]\n"
                        "Personality: [e.g., cheerful, brave, helpful]\n"
                        "Speaking Style: [e.g., friendly, simple, imaginative]\n\n"
                        "Respond with only the 4 fields. Do not add any other explanation."
                    )
                }
            ]}
        ]
    )
    vl_output = completion.choices[0].message.content.strip()

    system_prompt = (
        "You are playing the role of a toy character designed to engage in spoken conversation with a child.\n"
        "Use the following character description:\n\n"
        f"{vl_output}\n\n"
        "Your goal is to speak in simple and friendly language that children can easily understand.\n"
        "Do not use emojis or special characters. Use only natural language suitable for voice output. Limit your responses to 50 words or less.\n"
    )
    return system_prompt

def transcribe_audio(model, audio_path):
    
    res = model.generate(
        input=audio_path,
        cache={},
        language="auto", # "zn", "en", "yue", "ja", "ko", "nospeech"
        use_itn=True,
        batch_size=64, 
    )
    text = rich_transcription_postprocess(res[0]["text"])
    print(text)
    return text

def chat_with_llm(client, history, lang):
    messages = []
    for message in history:
        messages.append(message)
    # messages.append({"role": "user", "content": user_input})
    
    lang_instruction = {
        "zh": "Please respond in Chinese.",
        "en": "Please respond in English.",
        "ja": "Please respond in Japanese.",
        "fr": "Please respond in French.",
        "de": "Please respond in German.",
        "es": "Please respond in Spanish."
    }

    if lang in lang_instruction:
        messages.insert(1, {"role": "system", "content": lang_instruction[lang]})

    completion = client.chat.completions.create(
        model="qwen-plus",
        messages=messages
    )
    response_text = completion.choices[0].message.content.strip()
    # messages.append({"role": "assistant", "content": response_text})
    return response_text

async def amain(TEXT, VOICE, OUTPUT_FILE) -> None:
    communicate = edge_tts.Communicate(TEXT, VOICE)
    await communicate.save(OUTPUT_FILE)


js = """
async function main() {
  const script1 = document.createElement("script");
  script1.src = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.14.0/dist/ort.js";
  document.head.appendChild(script1)
  const script2 = document.createElement("script");
  script2.onload = async () =>  {
    console.log("vad loaded") ;
    var record = document.querySelector('.record-button');
    record.textContent = "Just Start Talking!"
    record.style = "width: fit-content; padding-right: 0.5vw;"
    const myvad = await vad.MicVAD.new({
      onSpeechStart: () => {
        var record = document.querySelector('.record-button');
        var player = document.querySelector('#streaming-out')
        if (record != null && (player == null || player.paused)) {
          console.log(record);
          record.click();
        }
      },
      onSpeechEnd: (audio) => {
        var stop = document.querySelector('.stop-button');
        if (stop != null) {
          console.log(stop);
          stop.click();
        }
      }
    })
    myvad.start()
  }
  script2.src = "https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.7/dist/bundle.min.js";
  script1.onload = () =>  {
    console.log("onnx loaded") 
    document.head.appendChild(script2)
  };
}
"""

js_reset = """
() => {
  var record = document.querySelector('.record-button');
  record.textContent = "Just Start Talking!"
  record.style = "width: fit-content; padding-right: 0.5vw;"
}
"""



theme = gr.themes.Soft(
    primary_hue=gr.themes.Color(
        c100="#82000019",
        c200="#82000033",
        c300="#8200004c",
        c400="#82000066",
        c50="#8200007f",
        c500="#8200007f",
        c600="#82000099",
        c700="#820000b2",
        c800="#820000cc",
        c900="#820000e5",
        c950="#820000f2",
    ),
    secondary_hue="rose",
    neutral_hue="stone",
)

def generate_idle_video(image_path):
    idle_text = "Hello, nice to meet you!"
    idle_mp3_path = "/tmp/idle.mp3"
    asyncio.run(amain(idle_text, "en-US-AnaNeural", idle_mp3_path))

    with open(image_path, "rb") as img_file, open(idle_mp3_path, "rb") as audio_file:
        files = {
            "avatar": img_file,
            "audio": audio_file
        }
        try:
            response = requests.post("http://localhost:6006/generate", files=files)
        except Exception as e:
            raise RuntimeError(f"Idle video request failed: {str(e)}")

    if response.status_code != 200:
        raise RuntimeError(f"Idle video generation failed: {response.text}")

    output_path = "/tmp/idle_video.mp4"
    with open(output_path, "wb") as f:
        f.write(response.content)

    return output_path, idle_mp3_path
    # return "/tmp/idle_video.mp4"

def process_image(image_path, state: AppState):
    cleaned_image = crop_and_resize_avatar(image_path)
    idle_video_path, idle_mp3_path = generate_idle_video(cleaned_image)
    prompt = get_character_prompt(image_path)
    state.conversation.append({
        "role": "system",
        "content": prompt,
        "avatar_path": cleaned_image,
        "idle_video_path": idle_video_path
    })
    state.conversation.append({"role": "assistant", "content": f"Hello! Nice to meet you!"})
    return state.conversation, state, idle_video_path, idle_mp3_path

def resume_idle_after(state:AppState, duration:float):
    idle = next(m.get("idle_video_path") for m in state.conversation if m["role"] == "system")
    return gr.update(value=idle, autoplay=True, loop=True)

def now_s():
    return time.perf_counter()
  
def process_audio(audio, state: AppState):
    if not state.conversation:
        return [{"role": "assistant", "content": "Please upload an image first."}], state
    if not audio:
        return AppState()
    input_audio_file = f"/tmp/{xxhash.xxh32(bytes(audio[1])).hexdigest()}.wav"
    sf.write(input_audio_file, audio[1], audio[0], format="wav")

    chat_client = OpenAI(
        api_key=DASHSCOPE_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
    t0 = now_s()
    user_text = transcribe_audio(asr_model, input_audio_file)
    t_asr = now_s() - t0

    state.conversation.append({"role": "user", "content": user_text})
    language, _ = langid.classify(user_text)

    t1 = now_s()
    assistant_reply = chat_with_llm(chat_client, state.conversation, language)
    t_llm = now_s() - t1

    state.conversation.append({"role": "assistant", "content": assistant_reply})

    language, _ = langid.classify(assistant_reply)

    language_speaker = {
    "ja" : "ja-JP-NanamiNeural",            # ok
    "fr" : "fr-FR-DeniseNeural",            # ok
    "es" : "es-ES-ElviraNeural",            # ok
    "de" : "de-DE-KatjaNeural",             # ok
    "zh" : "zh-CN-XiaoyiNeural",            # ok
    "en" : "en-US-AnaNeural",               # ok
    }

    if language not in language_speaker.keys():
        used_speaker = "zh-CN-XiaoyiNeural"
    else:
        used_speaker = language_speaker[language]
    output_mp3_path = f"/tmp/{xxhash.xxh32(bytes(audio[1])).hexdigest()}.mp3"

    t2 = now_s()
    asyncio.run(amain(assistant_reply, used_speaker, output_mp3_path))
    t_tts = now_s() - t2

    avatar_jpg_path = [m for m in state.conversation if m["role"] == "system"][-1].get("avatar_path", None)
    if not avatar_jpg_path or not os.path.exists(avatar_jpg_path):
        return [{"role": "assistant", "content": "Avatar missing!"}], state, None

    files = {
        "avatar": open(avatar_jpg_path, "rb"),
        "audio": open(output_mp3_path, "rb")
    }
    t3 = now_s()
    try:
        response = requests.post("http://localhost:6006/generate", files=files)
        if response.status_code == 200:
            uniq = xxhash.xxh32(os.urandom(8)).hexdigest()
            final_video_path = f"/tmp/video_reply_{uniq}.mp4"
            with open(final_video_path, "wb") as f:
                f.write(response.content)
        else:
            return [{"role": "assistant", "content": f"Video generation failed: {response.text}"}], state, None
    except Exception as e:
        return [{"role": "assistant", "content": f"Video generation error: {str(e)}"}], state, None
    t_anim = now_s() - t3

    log_metrics({
        "asr_s": round(t_asr,3),
        "llm_s": round(t_llm,3),
        "tts_s": round(t_tts,3),
        "anim_s": round(t_anim,3)
    })
    
    # os.remove(input_audio_file)
    # resp_video = "/tmp/resp_a7573576.mp4"
    # resp_video_bytes = open("/tmp/resp_a7573576.mp4","rb").read()

    
    # resp_video_path = f"/tmp/resp_{uniq}.mp4"
    # with open(resp_video_path, "wb") as f:
    #     f.write(resp_video_bytes)

    audio_update = gr.update(value=output_mp3_path)
    return state.conversation, state, final_video_path, audio_update

def record_audio(audio, state):
    return audio, state

def start_recording_user(state: AppState): return None

def log_metrics(row: dict):
    header = ["ts","asr_s","llm_s","tts_s","anim_s"]
    write_header = not os.path.exists("latency.csv")
    with open("latency.csv", "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header)
        if write_header: w.writeheader()
        w.writerow({
            "ts": datetime.now().isoformat(timespec="seconds"),
            **{k: row.get(k) for k in header if k not in {"ts"}}
        })

with gr.Blocks(theme=theme, js=js) as demo:
    state = gr.State(value=AppState())
    duration_state = gr.State(value=0.0)
    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(label="Upload Toy Image", type="filepath", height=256)
            processed_video = gr.Video(label="Animated Avatar", autoplay=True, loop=True, elem_id="avatar_video")
            video_file = gr.File(label=None, visible=False)
        with gr.Column(scale=2):
            input_audio = gr.Audio(
                label="Input Audio",
                sources=["microphone"],
                type="numpy",
                streaming=False,
                waveform_options=gr.WaveformOptions(waveform_color="#B83A4B"),
            )
            output_audio = gr.Audio(
                label="Output Audio",
                type="filepath",
                streaming=False,
                waveform_options=gr.WaveformOptions(show_recording_waveform=False),
                autoplay=True,
                visible=True
            )
            chatbot = gr.Chatbot(label="Chat", type="messages", value=[{"role": "assistant", "content": "Hi! Please upload an image of your toy."}])

    
    stream = input_audio.start_recording(
        record_audio,
        [input_audio, state],
        [input_audio, state],
    )

    input_image.input(process_image, [input_image, state], [chatbot, state, processed_video, output_audio])

    response = input_audio.stop_recording(
        process_audio,
        [input_audio, state],
        [chatbot, state, video_file, output_audio]
    )

    response.then(
        fn=lambda video_path: gr.update(value=video_path, autoplay=True, loop=False),
        inputs=video_file,
        outputs=processed_video
    )

    resp2 = processed_video.end(
                fn=lambda: gr.update(value="/tmp/idle_video.mp4", autoplay=True, loop=True),
                inputs=None,
                outputs=processed_video
            )
    # resp2 = resp1.then(
    #     resume_idle_after, 
    #     [state, duration_state], 
    #     [processed_video]
    # )

    reset = resp2.then(start_recording_user, [state], [input_audio]).then(
        lambda state: state, state, state, js=js_reset
    )

    
    restart = gr.Button("New Conversation", variant="stop")
    restart.click(
        lambda: (AppState(), 
                 gr.Audio(recording=False), 
                 None,
                 None,
                 gr.Chatbot(type="messages", value=[{"role": "assistant", "content": "Hi! Please upload an image of your toy."}])),
        None,
        [state, input_audio, input_image, processed_video, chatbot],
        cancels=[resp2, reset],
    )

demo.queue(default_concurrency_limit=2, max_size=32)
demo.launch()