import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .agent.api import AgentQueryGuard, companion_router, router as agent_router
from .agent.config import AgentSettings, load_agent_settings
from .agent.dependencies import AgentDependencyError, ensure_agent_dependencies
from .analyze import router as analyze_router
from .config import Settings, load_settings
from .services import currency, detection, ocr


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    ready: bool
    warmup_enabled: bool
    warmup_status: Literal["skipped", "warming", "ready", "failed"]
    detector_loaded: bool
    detector_warmed: bool
    ocr_reader_loaded: bool
    ocr_reader_warmed: bool
    agent_enabled: bool
    version: str


def _warmup_models() -> tuple[bool, bool, bool]:
    detector_ok = detection.warmup()
    ocr_ok = ocr.warmup()
    currency_ok = currency.warmup()
    return detector_ok, ocr_ok, currency_ok

settings = load_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)
logger.setLevel(settings.log_level)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting %s %s", app.title, app.version)
    runtime_cls = None
    if app.state.agent_settings.enabled:
        try:
            ensure_agent_dependencies()
            from .agent.http_runtime import Runtime as runtime_cls
        except AgentDependencyError:
            logger.error("Agent startup aborted: missing required optional agent dependencies")
            raise
        except ModuleNotFoundError as exc:
            top_name = (exc.name or "agent").split(".")[0]
            logger.error("Agent startup aborted: missing required optional dependency %s", top_name)
            raise AgentDependencyError((top_name,)) from None
    if app.state.settings.model_warmup:
        app.state.model_warmup_status = "warming"
        detector_ok, ocr_ok, currency_ok = await asyncio.to_thread(_warmup_models)
        warmed = detector_ok and ocr_ok
        app.state.model_warmup_status = "ready" if warmed else "failed"
        if warmed:
            logger.info("Startup model warm-up completed (currency_warmed=%s)", currency_ok)
        else:
            logger.warning("Startup model warm-up incomplete (detector=%s, ocr=%s, currency=%s)", detector_ok, ocr_ok, currency_ok)
    else:
        app.state.model_warmup_status = "skipped"
    if runtime_cls is not None:
        app.state.agent = runtime_cls(app.state.agent_settings)
    try:
        yield
    finally:
        if app.state.agent is not None:
            app.state.agent.close()
            app.state.agent = None


def create_app(
    agent_settings: AgentSettings | None = None,
    *,
    app_settings: Settings | None = None,
) -> FastAPI:
    runtime_settings = app_settings if app_settings is not None else load_settings()
    config = agent_settings or load_agent_settings()
    if config.enabled:
        try:
            ensure_agent_dependencies()
        except AgentDependencyError:
            logger.error("Agent initialization aborted: missing required optional agent dependencies")
            raise
    application = FastAPI(
        title="Visionassistant-minor",
        description="Backend API for the Visionassistant-minor visual assistance project.",
        version="0.1.0",
        lifespan=lifespan,
    )
    application.state.settings = runtime_settings
    application.state.model_warmup_status = "skipped"
    application.state.agent_settings = AgentSettings(enabled=config.enabled, max_plan_steps=config.max_plan_steps)
    application.state.agent = None
    application.add_middleware(
        CORSMiddleware,
        allow_origins=[origin for origin in runtime_settings.cors_origins if "*" not in origin],
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=[
            "Accept-Language",
            "Authorization",
            "Content-Type",
            "X-Camera-Mirrored",
            "X-Expected-Revision",
            "X-Frame-Timestamp-Ms",
            "X-Guidance-Task",
            "X-Include-Objects",
            "X-Proactive-Enabled",
            "X-Request-Sequence",
            "X-Watch-Object",
        ],
    )
    application.add_middleware(AgentQueryGuard)
    application.include_router(analyze_router)
    application.include_router(agent_router, include_in_schema=config.enabled)
    application.include_router(companion_router, include_in_schema=config.enabled)

    @application.get("/")
    def root() -> dict[str, str]:
        return {"name": application.title, "description": application.description, "version": application.version}

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": application.version}

    @application.get(
        "/health/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    def readiness(response: Response) -> ReadinessResponse:
        warmup_enabled = bool(application.state.settings.model_warmup)
        warmup_status = application.state.model_warmup_status
        detector_loaded = detection.is_loaded()
        detector_warmed = detection.is_warmed()
        ocr_reader_loaded = ocr.is_loaded()
        ocr_reader_warmed = ocr.is_warmed()
        ready = (
            warmup_status == "ready" and detector_warmed and ocr_reader_warmed
            if warmup_enabled
            else True
        )
        if not ready:
            response.status_code = 503
        return ReadinessResponse(
            status="ready" if ready else "not_ready",
            ready=ready,
            warmup_enabled=warmup_enabled,
            warmup_status=warmup_status,
            detector_loaded=detector_loaded,
            detector_warmed=detector_warmed,
            ocr_reader_loaded=ocr_reader_loaded,
            ocr_reader_warmed=ocr_reader_warmed,
            agent_enabled=application.state.agent is not None,
            version=application.version,
        )

    return application


app = create_app()
