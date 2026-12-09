import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .analyze import router as analyze_router
from .config import load_settings

settings = load_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)
logger.setLevel(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s %s", app.title, app.version)
    yield


app = FastAPI(
    title="Visionassistant-minor",
    description="Backend API for the Visionassistant-minor visual assistance project.",
    version="0.1.0",
    lifespan=lifespan,
)
app.state.settings = settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.include_router(analyze_router)


@app.get("/")
def root() -> dict[str, str]:
    return {"name": app.title, "description": app.description, "version": app.version}


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": app.version}
