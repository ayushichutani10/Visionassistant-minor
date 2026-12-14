import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .agent.api import AgentQueryGuard, router as agent_router
from .agent.config import AgentSettings, load_agent_settings
from .analyze import router as analyze_router
from .config import load_settings

settings = load_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)
logger.setLevel(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s %s", app.title, app.version)
    if app.state.agent_settings.enabled:
        from .agent.http_runtime import Runtime
        app.state.agent = Runtime(app.state.agent_settings)
    try:
        yield
    finally:
        if app.state.agent is not None:
            app.state.agent.close()
            app.state.agent = None


def create_app(agent_settings: AgentSettings | None = None) -> FastAPI:
    config = agent_settings or load_agent_settings()
    application = FastAPI(
        title="Visionassistant-minor",
        description="Backend API for the Visionassistant-minor visual assistance project.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.agent_settings = AgentSettings(enabled=config.enabled, max_plan_steps=config.max_plan_steps)
    application.state.agent = None
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[origin for origin in settings.cors_origins if "*" not in origin],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Expected-Revision"],
    )
    application.add_middleware(AgentQueryGuard)
    application.include_router(analyze_router)
    application.include_router(agent_router, include_in_schema=config.enabled)

    @application.get("/")
    def root() -> dict[str, str]:
        return {"name": application.title, "description": application.description, "version": application.version}

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": application.version}

    return application


app = create_app()
