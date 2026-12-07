# Hyundai Automotive Assistant

An AI-powered chatbot that helps users understand Hyundai vehicles using information from uploaded PDF brochures.

## Features
- User registration and login
- Upload, view and delete PDF brochures
- Ask questions about Hyundai vehicles
- Compare vehicle models and variants
- AI-generated answers with source references
- Account-specific document management

## Technologies Used
- Python and FastAPI
- HTML, CSS and JavaScript
- SQLite
- PyPDF
- Scikit-learn (TF-IDF)
- Google Gemini API
- JWT Authentication

## How to Run

1. Clone the repository.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Configure the required environment variables in a `.env` file.
4. Start the application:

```bash
uvicorn app:app --reload
```

5. Open `http://localhost:8000` in your browser.

## Deployment

The application is deployed using Render.

Live Application: https://hyundai-automotive-assistant.onrender.com

## GitHub Repository

https://github.com/CHILIVERIMEGHANA13/Hyundai-Automotive-Assistant
