import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.logging_config import setup_logging
from app.api import chat, image, eval as eval_api
from app.core.memory import memory
from app.core.retriever import retriever

setup_logging(settings.log_level)
log = logging.getLogger("app.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    log.info("[Main] Starting Christianity AI Assistant backend")
    log.info("[Main] Loading retriever (embeddings + Qdrant)")
    retriever.load()
    await memory.connect()
    log.info("[Main] Startup complete — ready to serve")
    yield
    log.info("[Main] Shutting down")
    await memory.close()


app = FastAPI(title="Christianity AI Assistant", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router, prefix="/api")
app.include_router(image.router, prefix="/api")
app.include_router(eval_api.router, prefix="/api")


@app.get("/")
async def root():
    return {"status": "ok", "service": "Christianity AI Assistant"}


@app.get("/health")
async def health():
    return {"status": "healthy"}