# tutor-ai

An AI-powered tutoring application built with a FastAPI backend and a React (Vite) frontend.

## Project Structure

- `backend/` — FastAPI API server with JWT authentication, MongoDB persistence, Google Gemini integration, and local Hugging Face Transformers / PyTorch analysis endpoints.
- `frontend/` — React 19 + Vite single-page application (`react-router-dom`, `lucide-react`).

## Getting Started

### Prerequisites

- Python 3.10+
- Node.js 18+
- MongoDB (local instance or MongoDB Atlas)
- Google Gemini API key

### Backend Setup

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Copy `backend/.envexample` to `backend/.env` and configure your values (`mongodb_url`, `mongodb_name`, `jwt_secret`, `frontend_url`, `gemini_api_key`, `gemini_model`, and pricing settings).

Start the backend server:

```bash
python run.py
```

The API runs at `http://127.0.0.1:8000` (interactive docs at `http://127.0.0.1:8000/docs`).

### Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

The frontend runs at `http://localhost:5173`.
