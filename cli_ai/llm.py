"""LLM abstraction layer.

Supports two backends:
  • anthropic  — uses the Claude API (default when ANTHROPIC_API_KEY is set)
  • ollama     — uses a local Ollama instance (set LLM_BACKEND=ollama)

The active backend is resolved at call-time so users can switch via env vars
without restarting their shell.
"""

from __future__ import annotations

import json
import os
import platform
import re
from typing import Literal


BackendType = Literal["anthropic", "ollama"]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_commands(prompt: str, n: int = 3) -> list[tuple[str, str]]:
    """
    Ask the configured LLM to suggest *n* shell commands for *prompt*.

    Returns a list of (command, description) tuples.
    Raises RuntimeError if no backend is available.
    """
    backend = _detect_backend()
    if backend == "anthropic":
        return _anthropic_generate(prompt, n)
    return _ollama_generate(prompt, n)


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------


def _detect_backend() -> BackendType:
    explicit = os.environ.get("LLM_BACKEND", "").lower()
    if explicit == "ollama":
        return "ollama"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    raise RuntimeError(
        "No LLM backend configured.\n"
        "Set ANTHROPIC_API_KEY for the Claude API, or set LLM_BACKEND=ollama "
        "to use a local Ollama instance."
    )


# ---------------------------------------------------------------------------
# Shared prompt builder
# ---------------------------------------------------------------------------

def _get_env_context() -> str:
    """Return a compact string describing the current OS/shell environment."""
    system = platform.system()
    if system == "Darwin":
        os_name = f"macOS {platform.mac_ver()[0]}"
    elif system == "Linux":
        try:
            import distro  # noqa: PLC0415
            os_name = f"Linux ({distro.name(pretty=True)})"
        except ImportError:
            os_name = f"Linux ({platform.version()})"
    else:
        os_name = f"{system} {platform.release()}"

    arch = platform.machine()
    shell = os.path.basename(os.environ.get("SHELL", "sh"))
    return f"OS: {os_name} | Arch: {arch} | Shell: {shell}"


_SYSTEM_PROMPT_TEMPLATE = (
    "You are a shell command expert. "
    "When given a natural-language description of a task, respond with a JSON array "
    "of exactly {n} objects. Each object must have two string fields: "
    '"command" (the shell command) and "description" (a brief explanation). '
    "Return ONLY the JSON array — no markdown fences, no prose. "
    "Tailor all commands for the user's environment: {env_context}."
)

_USER_TEMPLATE = "Task: {prompt}\n\nRespond with a JSON array of {n} shell command objects."


def _build_messages(prompt: str, n: int) -> tuple[str, str]:
    system = _SYSTEM_PROMPT_TEMPLATE.format(n=n, env_context=_get_env_context())
    user = _USER_TEMPLATE.format(prompt=prompt, n=n)
    return system, user


def _parse_response(text: str, n: int) -> list[tuple[str, str]]:
    """
    Extract up to *n* (command, description) pairs from a raw LLM response.
    Gracefully handles markdown code fences if the model adds them anyway.
    """
    # Strip possible ```json ... ``` fences
    text = re.sub(r"```[a-z]*\n?", "", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Attempt to pull the first [...] block
        m = re.search(r"\[.*\]", text, re.DOTALL)
        if not m:
            raise ValueError(f"Could not parse LLM response as JSON:\n{text}")
        data = json.loads(m.group())

    results: list[tuple[str, str]] = []
    for item in data[:n]:
        cmd = str(item.get("command", "")).strip()
        desc = str(item.get("description", "")).strip()
        if cmd:
            results.append((cmd, desc))
    return results


# ---------------------------------------------------------------------------
# Anthropic backend
# ---------------------------------------------------------------------------


def _anthropic_generate(prompt: str, n: int) -> list[tuple[str, str]]:
    import anthropic  # noqa: PLC0415

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    system, user = _build_messages(prompt, n)

    message = client.messages.create(
        model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-4-6"),
        max_tokens=512,
        system=system,
        messages=[{"role": "user", "content": user}],
    )
    raw = message.content[0].text
    return _parse_response(raw, n)


# ---------------------------------------------------------------------------
# Ollama backend
# ---------------------------------------------------------------------------


def _ollama_generate(prompt: str, n: int) -> list[tuple[str, str]]:
    """Call a locally running Ollama instance via its HTTP API."""
    import urllib.request  # stdlib — no extra dependency  # noqa: PLC0415

    host = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    model = os.environ.get("OLLAMA_MODEL", "llama3")
    system, user = _build_messages(prompt, n)

    payload = json.dumps(
        {
            "model": model,
            "prompt": f"{system}\n\n{user}",
            "stream": False,
        }
    ).encode()

    req = urllib.request.Request(
        f"{host}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read())
    raw = body.get("response", "")
    return _parse_response(raw, n)
