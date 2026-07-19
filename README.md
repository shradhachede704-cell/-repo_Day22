# -repo_Day22
Python Intermediate Day 22 Assignment
# Day 22 – Conversation Memory

## Objective

Upgrade the RAG chatbot by adding conversation memory.

## Features

- Load PDF
- Split into chunks
- Generate embeddings
- Store vectors using FAISS
- Retrieve relevant chunks
- Remember previous conversation
- Answer follow-up questions

## Installation

```bash
pip install -r requirements.txt
```

## Create .env

```
GOOGLE_API_KEY=YOUR_API_KEY
```

## Run

```bash
python chatbot.py
```

## Example

You:
```
What is AI?
```

Bot:
```
Artificial Intelligence is...
```

You:
```
Explain it simply.
```

Bot:
```
AI means making computers think and learn like humans...
```
