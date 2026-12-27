"""Shared API configuration. Never infer a credential's destination from model alone."""
import os
from urllib.parse import urlsplit

DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
MIMO_URL = "https://api.xiaomimimo.com/v1/chat/completions"
FLASH = "deepseek-flash"
FLASH_ALIASES = {FLASH, "deepseek-v4-flash", "deepseek-v4-flash-vision-exp"}


def is_deepseek(url):
    try:
        p = urlsplit(url)
        return p.scheme == "https" and p.netloc == "api.deepseek.com"
    except ValueError:
        return False


def _default_model(url):
    return FLASH if is_deepseek(url) else "mimo-v2.5"


def load_config(model_var="LLM_MODEL", prefer_deepseek=False):
    url, model = os.environ.get("LLM_API_URL", ""), os.environ.get(model_var, "")
    if model_var == "VLM_MODEL" and not model:
        model = os.environ.get("LLM_MODEL", "")
    if os.environ.get("LLM_API_KEY"):
        url = url or MIMO_URL
        return os.environ["LLM_API_KEY"], url, model or _default_model(url)
    if os.environ.get("DEEPSEEK_API_KEY"):
        url = url or DEEPSEEK_URL
        return os.environ["DEEPSEEK_API_KEY"], url, model or FLASH
    keys = {}
    try:
        with open(os.path.expanduser("~/.dsh/.credentials.yaml"), encoding="utf-8") as f:
            for line in f:
                name, sep, value = line.strip().partition(":")
                if sep and name in ("XIAOMI_API_KEY", "DEEPSEEK_API_KEY"):
                    keys[name] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    order = ("DEEPSEEK_API_KEY", "XIAOMI_API_KEY") if prefer_deepseek else ("XIAOMI_API_KEY", "DEEPSEEK_API_KEY")
    # A credential read from disk always stays paired with its official endpoint.
    for name in order:
        if keys.get(name):
            endpoint = DEEPSEEK_URL if name == "DEEPSEEK_API_KEY" else MIMO_URL
            return keys[name], endpoint, (model if not url or url == endpoint else "") or _default_model(endpoint)
    return "", url, model
