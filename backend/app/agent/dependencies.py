"""Startup dependency guard for optional LangGraph agent execution."""

from importlib.util import find_spec
import sys

REQUIRED_AGENT_PACKAGES: tuple[str, ...] = ("langgraph", "langsmith")


class AgentDependencyError(RuntimeError):
    """Raised when AGENT_ENABLED=true without required optional agent packages."""

    def __init__(self, missing: tuple[str, ...]):
        self.missing = tuple(dict.fromkeys(pkg for pkg in missing if pkg))
        packages = ", ".join(self.missing) if self.missing else "optional agent packages"
        super().__init__(
            f"AGENT_ENABLED=true requires optional agent dependencies that are not installed "
            f"(missing: {packages}). Install the agent environment with "
            f"'python -m pip install -r backend/requirements-agent.txt "
            f"-c backend/constraints-macos-arm64-py311.txt' "
            f"or set AGENT_ENABLED=false for core-only mode."
        )


def missing_agent_dependencies() -> tuple[str, ...]:
    """Return missing top-level agent package names without importing them."""
    missing: list[str] = []
    for package in REQUIRED_AGENT_PACKAGES:
        if package in sys.modules and sys.modules[package] is None:
            missing.append(package)
            continue
        try:
            if find_spec(package) is None:
                missing.append(package)
        except (ModuleNotFoundError, ValueError):
            missing.append(package)
    return tuple(missing)


def ensure_agent_dependencies() -> None:
    """Fail clearly when AGENT_ENABLED=true and optional agent packages are absent."""
    missing = missing_agent_dependencies()
    if missing:
        raise AgentDependencyError(missing)
