from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from app.routes import health, evaluate

app = FastAPI(
    title="Heuristic Evaluator — AI Service",
    description="Automated UI/UX heuristic evaluation using YOLOv8, EasyOCR, and Gemini.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Tighten this in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router, prefix="/api/v1", tags=["Health"])
app.include_router(evaluate.router, prefix="/api/v1", tags=["Evaluation"])


@app.on_event("startup")
async def startup():
    logger.info("AI Service starting up...")
    logger.info("Docs available at http://localhost:8001/docs")
