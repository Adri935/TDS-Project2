from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from pydantic import BaseModel, HttpUrl, ValidationError
import os
from dotenv import load_dotenv
from agent import QuizAgent
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

load_dotenv()

app = FastAPI()

QUIZ_SECRET = os.getenv("QUIZ_SECRET")

class QuizRequest(BaseModel):
    email: str
    secret: str
    url: HttpUrl

async def run_quiz_task(url: str, email: str, secret: str):
    logger.info(f"Starting quiz task for {email} at {url}")
    agent = QuizAgent()
    result = await agent.solve_quiz(str(url), email, secret)
    logger.info(f"Quiz task completed: {result}")

@app.post("/run")
async def run_quiz(request: Request, background_tasks: BackgroundTasks):
    try:
        body = await request.json()
        quiz_request = QuizRequest(**body)
    except ValidationError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON or missing fields")
    except Exception as e:
        logger.error(f"Invalid JSON: {e}")
        raise HTTPException(status_code=400, detail="Invalid JSON")

    if quiz_request.secret != QUIZ_SECRET:
        logger.warning(f"Invalid secret provided: {quiz_request.secret}")
        raise HTTPException(status_code=403, detail="Invalid secret")
    
    background_tasks.add_task(run_quiz_task, str(quiz_request.url), quiz_request.email, quiz_request.secret)
    
    return {"message": "Quiz started", "status": "processing"}

@app.head("/health")
async def health_check():
    return {"status": "ok", "message": "AI Quiz Agent is running"}

@app.get("/")
async def root():
    return {"message": "AI Quiz Agent is running"}
