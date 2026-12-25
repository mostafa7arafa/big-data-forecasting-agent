"""One factory for every chat model the analyst can run on.

A model spec is ``"<provider>:<model id>"`` with provider in ``openai``,
``openrouter`` or ``nanogpt``. An ``openrouter`` id may end in ``@<effort>``
(``@none``, ``@low``...) to set how much the model thinks; without it the
provider's own default applies. The spec defaults to ``ANALYST_MODEL``; keys
come from the environment through :class:`analyst.config.Settings`. Building a
model never touches the network — only the first call does. OpenAI models
whose catalogue entry (``config/models.yaml``) sets ``reasoning_summary`` run
on the Responses API with reasoning summaries on.
"""

from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_openrouter import ChatOpenRouter

from analyst.config import Settings, get_settings
from analyst.errors import InvalidRequestError
from analyst.providers.catalog import MODEL_SPEC_KEY, model_info

__all__ = ["PROVIDERS", "get_model"]

#: provider name -> the environment variable that carries its key.
_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "nanogpt": "NANOGPT_API_KEY",
}

PROVIDERS = tuple(_KEY_ENV)

#: thinking efforts ChatOpenRouter accepts.
_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh")


def _parse(spec: str) -> tuple[str, str]:
    provider, _, model_id = spec.partition(":")
    provider = provider.strip().lower()
    model_id = model_id.strip()
    if provider not in _KEY_ENV:
        raise InvalidRequestError(
            f"unknown model provider {provider!r} in spec {spec!r}",
            hint=(
                "use '<provider>:<model id>' with provider one of "
                + ", ".join(PROVIDERS)
            ),
        )
    if not model_id:
        raise InvalidRequestError(
            f"missing model id in spec {spec!r}",
            hint="use '<provider>:<model id>', e.g. 'openai:gpt-6-luna'",
        )
    return provider, model_id


def _split_effort(provider: str, model_id: str, spec: str) -> tuple[str, str | None]:
    model_id, at, effort = model_id.partition("@")
    if not at:
        return model_id, None
    if provider != "openrouter" or effort not in _EFFORTS:
        raise InvalidRequestError(
            f"cannot set thinking effort {effort!r} in spec {spec!r}",
            hint="only openrouter models take one: @" + ", @".join(_EFFORTS),
        )
    return model_id, effort


def _api_key(settings: Settings, provider: str) -> str:
    secret = getattr(settings, f"{provider}_api_key")
    if secret is None or not secret.get_secret_value():
        env_var = _KEY_ENV[provider]
        raise InvalidRequestError(
            f"no API key configured for provider {provider!r}",
            hint=f"set {env_var} in the environment (or .env) and retry",
        )
    return secret.get_secret_value()


def get_model(
    spec: str | None = None, *, settings: Settings | None = None
) -> BaseChatModel:
    """Build the chat model named by ``spec`` (default: ``settings.model``)."""
    settings = get_settings() if settings is None else settings
    full = settings.model if spec is None else spec
    provider, model_id = _parse(full)
    model_id, effort = _split_effort(provider, model_id, full)
    api_key = _api_key(settings, provider)
    # Loads the catalogue for every provider: the live trace prices from it
    # without touching the disk (``cached_model_info``).
    info = model_info(full, settings=settings)
    meta = {MODEL_SPEC_KEY: full}

    if provider == "openrouter":
        return ChatOpenRouter(
            model=model_id,
            api_key=api_key,
            reasoning={"effort": effort} if effort else None,
            # Claude caches a prompt only when asked; the others do it by themselves.
            model_kwargs={"cache_control": {"type": "ephemeral"}}
            if model_id.startswith("anthropic/")
            else {},
            metadata=meta,
        )
    if provider == "nanogpt":
        return ChatOpenAI(
            model=model_id, base_url=settings.nanogpt_base_url, api_key=api_key,
            metadata=meta,
        )
    if info is not None and info.reasoning_summary:
        # Reasoning summaries are a Responses API feature: opt-in per catalogue entry.
        return ChatOpenAI(
            model=model_id,
            api_key=api_key,
            use_responses_api=True,
            reasoning={"summary": "auto"},
            metadata=meta,
        )
    return ChatOpenAI(model=model_id, api_key=api_key, metadata=meta)
