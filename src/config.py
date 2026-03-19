import logging
import os
from pathlib import Path

import colorlog
import torch

from gpu_select import auto_select_visible_gpu

_AUTO_SELECTED_GPU = auto_select_visible_gpu()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SHAPE_DIV = int(os.environ.get("SHAPE_DIV", "1"))

LLM_CACHE_ENV = "INFERCHECK_LLM_CACHE"
DEFAULT_LLM_CACHE_PATH: Path = Path.home() / ".cache" / "infercheck" / "llm_cache.json"
LLM_API_KEY_ENV = "key"
LLM_BASE_URL_ENV = "base_url"
DEFAULT_LLM_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_MODEL = "deepseek-chat"
# DEFAULT_LLM_MODEL = "./Qwen2.5-32B-Instruct/"


def _expand_cache_path(raw: str | Path) -> Path | None:
    candidate = raw.expanduser() if isinstance(raw, Path) else Path(raw).expanduser()
    return candidate if candidate.name else None


def resolve_llm_cache_path(path: str | Path | None = None) -> Path | None:
    if path is not None:
        if isinstance(path, str) and path.lower() in {"disabled", "none"}:
            return None
        return _expand_cache_path(path)

    env_path = os.environ.get(LLM_CACHE_ENV)
    if env_path and env_path.lower() in {"disabled", "none"}:
        return None
    if env_path:
        return _expand_cache_path(env_path)
    return DEFAULT_LLM_CACHE_PATH


def resolve_llm_api_key(value: str | None = None) -> str | None:
    return value or os.environ.get(LLM_API_KEY_ENV)


def resolve_llm_base_url(value: str | None = None) -> str:
    resolved = value or os.environ.get(LLM_BASE_URL_ENV) or DEFAULT_LLM_BASE_URL
    return resolved.rstrip("/")


def resolve_llm_model_path(value: str | None = None) -> str:
    return value or DEFAULT_LLM_MODEL


def setup_logging():
    root = logging.getLogger()

    if root.handlers:
        return

    handler = colorlog.StreamHandler()
    handler.setFormatter(
        colorlog.ColoredFormatter(
            "%(log_color)s[%(levelname)-8s]%(reset)s "
            "%(cyan)s%(filename)s:%(lineno)d%(reset)s "
            "- %(message)s",
        )
    )

    root.addHandler(handler)

    level = os.getenv("LOGLEVEL", "INFO").upper()
    root.setLevel(getattr(logging, level, logging.INFO))
