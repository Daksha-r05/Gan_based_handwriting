# ScrabbleGAN Full-Stack Application

## How to Run the Complete Application

### 1. Start the Backend API Server

In one terminal window:
```bash
cd /Users/sriranga/newanndl/ScrabbleGAN
/usr/bin/python3 api.py
```

The API will start on `http://localhost:5000`

### 2. Open the Frontend

In your browser, open:
```
file:///Users/sriranga/newanndl/ScrabbleGAN/frontend/index.html
```

Or simply double-click `frontend/index.html` in Finder.

### 3. Use the Application

1. Type any text in the input field (e.g., "Hello World")
2. Click "Generate Handwriting"
3. The AI will generate realistic handwriting for your text
4. Download the result or view individual words in the gallery

## Features

- **Real-time Generation**: Type text and see it converted to handwriting instantly
- **Sentence Stitching**: Words are automatically combined into a sentence
- **Download**: Save generated handwriting as PNG images
- **Gallery**: View your recent generations
- **Premium UI**: Modern glassmorphism design with smooth animations

## Technical Stack

- **Backend**: Flask API with PyTorch model (Epoch 50)
- **Frontend**: Vanilla HTML/CSS/JavaScript
- **Model**: ScrabbleGAN trained on 19,141 custom handwriting samples
- **GPU Acceleration**: MPS (Apple Silicon) with CPU fallback for Recognizer

## API Endpoints

- `POST /api/generate` - Generate handwriting from text
- `GET /api/health` - Check API status
