# Krypton AI

An independent AI assistant developed by Krypton Technology.

## Features

- AI Conversations
- User Accounts
- Chat History
- Persian and English
- Local AI Engine
- SQLite Database
- Responsive Interface
- Independent Backend

## Technology

- Python
- FastAPI
- SQLite
- HTML
- CSS
- JavaScript
- Ollama

## AI Engine

Krypton AI uses a locally running open-source
language model through Ollama.

No OpenAI API key is required.

## Installation

Install Python and Ollama.

Install dependencies:

    pip install -r requirements.txt

Download the starter model:

    ollama pull qwen2.5:0.5b

Run:

    uvicorn app.main:app --host 127.0.0.1 --port 8000

Open:

    http://127.0.0.1:8000

## Developer

Krypton Technology

## Version

1.0.0