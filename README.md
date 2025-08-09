# Interactive Toy Chatbot with Animation

This project implements an **interactive multimodal chatbot** that transforms a user-provided toy image and speech input into a **personalized, animated talking character**.  
It integrates **vision-language models**, **ASR**, **LLMs**, **TTS**, and **lip-sync animation** into a cohesive pipeline.

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/JaydenZhou01/avatar-chat.git
cd avatar-chat
```

This project uses [uv](https://github.com/astral-sh/uv) for dependency management and virtual environments.  

### 1. Install uv
Follow the installation guide:  
[https://docs.astral.sh/uv/getting-started/installation/](https://docs.astral.sh/uv/getting-started/installation/)

Example (Linux/macOS):
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```
### 2. Create the virtual environment and install dependencies
```bash
uv venv
source .venv/bin/activate  # (Linux/macOS)

uv sync
```

### 3. Set API keys
```bash
export DASHSCOPE_API_KEY="your_api_key_here" #(Linux/macOS)
```

## 🚀 Usage
Run the chatbot:
```bash
uv run python main.py
or
uv run gradio main.py
```

