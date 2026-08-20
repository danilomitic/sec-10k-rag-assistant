"""Step 5 - a thin, provider-agnostic wrapper around the language model.

Only the final wording of the answer needs an LLM; retrieval is entirely local.
That makes the provider a swappable detail rather than a dependency baked
through the codebase, so the project runs for free on Ollama and can be pointed
at a hosted model by changing one line in `.env`.
"""

from __future__ import annotations

from collections.abc import Iterator

from . import config
from .errors import ConfigurationError, ProviderError, ProviderTimeoutError

# Kept as the name the rest of the code raises and catches; it is the provider
# layer's own error type, and it sits inside the shared taxonomy so the API can
# map it to a status code without knowing which provider was in use.
LLMError = ProviderError


def _complete_ollama(prompt: str, system: str) -> str:
    import requests

    try:
        response = requests.post(
            f"{config.OLLAMA_HOST}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": False,
                "options": {
                    "temperature": config.LLM_TEMPERATURE,
                    "num_predict": config.LLM_MAX_TOKENS,
                    # Ollama defaults to a 4096-token context. A four-company
                    # comparison sends more than that, and the overflow is
                    # dropped silently - the answer still reads fluently, it
                    # just stops being based on all the retrieved evidence.
                    "num_ctx": config.OLLAMA_CONTEXT_TOKENS,
                },
            },
            timeout=300,  # an 8B model on CPU is not fast
        )
    except requests.exceptions.Timeout as exc:
        raise ProviderTimeoutError(
            f"Ollama did not respond within the timeout: {exc}",
            user_message=(
                "The local model took too long to respond. On CPU an answer "
                "can take a couple of minutes; try a shorter question or a "
                "hosted provider."
            ),
        ) from exc
    except requests.exceptions.ConnectionError as exc:
        raise ProviderError(
            f"could not reach Ollama at {config.OLLAMA_HOST}: {exc}",
            user_message=(
                f"Could not reach Ollama at {config.OLLAMA_HOST}. Is it running? "
                f"Start it, then check the model is installed: "
                f"ollama pull {config.OLLAMA_MODEL}"
            ),
        ) from exc

    if response.status_code == 404:
        raise LLMError(
            f"Ollama does not have the model '{config.OLLAMA_MODEL}'. "
            f"Install it with: ollama pull {config.OLLAMA_MODEL}"
        )
    response.raise_for_status()
    return response.json()["message"]["content"].strip()


def _complete_claude(prompt: str, system: str) -> str:
    if not config.ANTHROPIC_API_KEY:
        raise ConfigurationError(
            "ANTHROPIC_API_KEY is not set",
            user_message="The Claude provider is selected but no API key is configured.",
        )

    try:
        import anthropic
    except ImportError as exc:
        raise LLMError("The `anthropic` package is not installed.") from exc

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=config.CLAUDE_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    )
    block = message.content[0]
    text = getattr(block, "text", None)
    if text is None:
        # Anthropic responses can carry non-text blocks; only text is expected
        # here, and anything else means the request did not do what we assumed.
        raise ProviderError(
            f"Claude returned a {type(block).__name__} rather than text",
            user_message="The model returned an unexpected response. Please try again.",
        )
    return text.strip()


def _complete_openai(prompt: str, system: str) -> str:
    if not config.OPENAI_API_KEY:
        raise ConfigurationError(
            "OPENAI_API_KEY is not set",
            user_message="The OpenAI provider is selected but no API key is configured.",
        )

    try:
        from openai import OpenAI
    except ImportError as exc:
        raise LLMError("The `openai` package is not installed.") from exc

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    completion = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
    )
    content = completion.choices[0].message.content
    if content is None:
        # A completion with no content is a provider-side refusal or a filtered
        # response, not a crash worth propagating as an AttributeError.
        raise ProviderError(
            "OpenAI returned a completion with no content",
            user_message="The model returned an empty response. Please try again.",
        )
    return content.strip()


def _stream_ollama(prompt: str, system: str) -> Iterator[str]:
    import json

    import requests

    try:
        response = requests.post(
            f"{config.OLLAMA_HOST}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                "stream": True,
                "options": {
                    "temperature": config.LLM_TEMPERATURE,
                    "num_predict": config.LLM_MAX_TOKENS,
                    "num_ctx": config.OLLAMA_CONTEXT_TOKENS,
                },
            },
            stream=True,
            timeout=300,
        )
    except requests.exceptions.Timeout as exc:
        raise ProviderTimeoutError(f"Ollama timed out while streaming: {exc}") from exc
    except requests.exceptions.ConnectionError as exc:
        raise ProviderError(
            f"could not reach Ollama at {config.OLLAMA_HOST}: {exc}",
            user_message=f"Could not reach Ollama at {config.OLLAMA_HOST}. Is it running?",
        ) from exc

    response.raise_for_status()

    for line in response.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        piece = chunk.get("message", {}).get("content", "")
        if piece:
            yield piece
        if chunk.get("done"):
            break


def _stream_claude(prompt: str, system: str) -> Iterator[str]:
    if not config.ANTHROPIC_API_KEY:
        raise ConfigurationError(
            "ANTHROPIC_API_KEY is not set",
            user_message="The Claude provider is selected but no API key is configured.",
        )

    import anthropic

    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    with client.messages.stream(
        model=config.CLAUDE_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        system=system,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        yield from stream.text_stream


def _stream_openai(prompt: str, system: str) -> Iterator[str]:
    if not config.OPENAI_API_KEY:
        raise ConfigurationError(
            "OPENAI_API_KEY is not set",
            user_message="The OpenAI provider is selected but no API key is configured.",
        )

    from openai import OpenAI

    client = OpenAI(api_key=config.OPENAI_API_KEY)
    stream = client.chat.completions.create(
        model=config.OPENAI_MODEL,
        max_tokens=config.LLM_MAX_TOKENS,
        temperature=config.LLM_TEMPERATURE,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        stream=True,
    )
    for chunk in stream:
        piece = chunk.choices[0].delta.content
        if piece:
            yield piece


PROVIDERS = {
    "ollama": _complete_ollama,
    "claude": _complete_claude,
    "openai": _complete_openai,
}

STREAMERS = {
    "ollama": _stream_ollama,
    "claude": _stream_claude,
    "openai": _stream_openai,
}


def complete(prompt: str, system: str = "", provider: str | None = None) -> str:
    """Send `prompt` to the configured provider and return the answer text."""
    name = (provider or config.LLM_PROVIDER).lower()

    if name not in PROVIDERS:
        raise LLMError(f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(PROVIDERS)}")

    return PROVIDERS[name](prompt, system)


def stream(prompt: str, system: str = "", provider: str | None = None) -> Iterator[str]:
    """Yield the answer in pieces as the model produces it.

    An 8B model on CPU took 99-150 seconds per answer when measured with
    scripts/benchmark.py. Streaming does not make it faster, but watching the
    text appear is the difference between a system that looks slow and one that
    looks broken.
    """
    name = (provider or config.LLM_PROVIDER).lower()

    if name not in STREAMERS:
        raise LLMError(f"Unknown LLM_PROVIDER '{name}'. Choose one of: {', '.join(STREAMERS)}")

    return STREAMERS[name](prompt, system)


def describe(provider: str | None = None) -> str:
    """Human-readable name of the active model, for logs and the UI."""
    name = (provider or config.LLM_PROVIDER).lower()
    return {
        "ollama": f"Ollama / {config.OLLAMA_MODEL}",
        "claude": f"Claude / {config.CLAUDE_MODEL}",
        "openai": f"OpenAI / {config.OPENAI_MODEL}",
    }.get(name, name)
