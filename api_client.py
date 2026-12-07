import os
import requests
import time
import logging
import json
from threading import BoundedSemaphore, Lock
from typing import Any, Optional

# Configure logging with more detail
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

_OPENROUTER_PROVIDER_MAP: dict[str, dict[str, Any]] = {}
_OPENROUTER_PROVIDER_LOCK = Lock()
_SEEN_PROVIDER_FINGERPRINTS: set[tuple[str, Optional[str], Optional[str]]] = set()
_OBSERVED_PROVIDER_STATS: dict[str, dict[str, Any]] = {}
_MODEL_CONCURRENCY_SEMAPHORES: dict[str, BoundedSemaphore] = {}


def set_model_max_concurrency(model: str, limit: int) -> None:
    """Cap concurrent in-flight HTTP requests for a specific model (queued via semaphore)."""
    if limit <= 0:
        return
    with _OPENROUTER_PROVIDER_LOCK:
        _MODEL_CONCURRENCY_SEMAPHORES[model] = BoundedSemaphore(limit)


def register_model_providers(providers: dict[str, dict[str, Any]]) -> None:
    """Register per-model OpenRouter provider routing locks (e.g. from provider_locks_zh.json)."""
    with _OPENROUTER_PROVIDER_LOCK:
        for model_id, provider_cfg in providers.items():
            if provider_cfg:
                _OPENROUTER_PROVIDER_MAP[model_id] = dict(provider_cfg)


def get_registered_model_providers() -> dict[str, dict[str, Any]]:
    """Return a copy of registered OpenRouter provider routing locks."""
    with _OPENROUTER_PROVIDER_LOCK:
        return {m: dict(cfg) for m, cfg in _OPENROUTER_PROVIDER_MAP.items()}


def _record_observed_provider(
    model: str,
    actual_provider: Optional[str],
    system_fingerprint: Optional[str],
    api_url: str,
) -> None:
    """Accumulate per-model observed provider and fingerprint provenance."""
    provider_label = actual_provider or "<unspecified>"
    with _OPENROUTER_PROVIDER_LOCK:
        entry = _OBSERVED_PROVIDER_STATS.setdefault(
            model,
            {
                "call_count": 0,
                "providers": {},
                "system_fingerprints": [],
                "base_urls": [],
            },
        )
        entry["call_count"] += 1
        entry["providers"][provider_label] = entry["providers"].get(provider_label, 0) + 1
        if system_fingerprint and system_fingerprint not in entry["system_fingerprints"]:
            entry["system_fingerprints"].append(system_fingerprint)
        if api_url and api_url not in entry["base_urls"]:
            entry["base_urls"].append(api_url)


def consume_observed_provider_stats() -> dict[str, dict[str, Any]]:
    """Return and clear accumulated observed provider stats since last flush."""
    with _OPENROUTER_PROVIDER_LOCK:
        snapshot = {
            model: {
                "call_count": info["call_count"],
                "providers": dict(info["providers"]),
                "system_fingerprints": list(info["system_fingerprints"]),
                "base_urls": list(info["base_urls"]),
            }
            for model, info in _OBSERVED_PROVIDER_STATS.items()
        }
        _OBSERVED_PROVIDER_STATS.clear()
        return snapshot


def _resolve_openrouter_provider(
    model: str,
    provider: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    if provider is not None:
        return dict(provider)
    with _OPENROUTER_PROVIDER_LOCK:
        registered = _OPENROUTER_PROVIDER_MAP.get(model)
        return dict(registered) if registered is not None else None


class APIError(Exception):
    """Custom exception for API-related errors."""
    pass

def print_messages(messages):
    """
    Pretty-print a messages list with roles, names, and escaped newlines rendered.
    """
    print("\n=== Messages ===")
    for i, msg in enumerate(messages, 1):
        role = msg.get("role", "<no role>")
        name = msg.get("name")
        header = f"[{i}] Role: {role}"
        if name:
            header += f" | Name: {name}"
        print(header)
        print("-" * len(header))

        content = msg.get("content", "")
        if isinstance(content, str):
            # Render escaped chars like \n as real line breaks
            try:
                content = content.encode("utf-8").decode("unicode_escape")
            except UnicodeDecodeError:
                pass
            print(content.strip())
        elif isinstance(content, list):
            # Handle multi-part content (e.g., tool calls + text)
            for part in content:
                if part.get("type") == "text":
                    text_val = part.get("text", "")
                    try:
                        text_val = text_val.encode("utf-8").decode("unicode_escape")
                    except UnicodeDecodeError:
                        pass
                    print(text_val.strip())
                else:
                    print(json.dumps(part, indent=2, ensure_ascii=False))
        else:
            print(json.dumps(content, indent=2, ensure_ascii=False))

        print()  # Blank line between messages


def get_completion(
    model: str,
    messages: list,
    api_key: str,
    base_url: str,
    site_url: str,
    max_retries: int = 7,
    backoff_factor: float = 2.0,
    max_tokens: Optional[int] = None,
    provider: Optional[dict[str, Any]] = None,
    reasoning_effort: Optional[str] = None,
    timeout: int = 600,
):
    """
    Gets a completion from a generic OpenAI-compatible API with retries.
    """
    if not api_key:
        raise APIError(f"API key is missing for model {model}.")
    
    # Detect if this is Anthropic API
    is_anthropic = "anthropic.com" in base_url
    
    if is_anthropic:
        # Anthropic API path
        api_url = base_url
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }
        
        # Convert messages to Anthropic format
        anthropic_messages = []
        system_message = None
        
        for msg in messages:
            if msg["role"] == "system":
                system_message = msg["content"]
            else:
                anthropic_messages.append({
                    "role": msg["role"],
                    "content": msg["content"]
                })
        
        payload = {
            "model": model,
            "messages": anthropic_messages,
            "max_tokens": max_tokens if max_tokens is not None else 16384,
        }
        
        if system_message:
            payload["system"] = system_message
        
        # disable reasoning for all anthropic models
        payload['thinking'] = {
            "type": "disabled"
        }
    else:
        # OpenAI-compatible path: normalize bare OpenRouter base URLs
        api_url = base_url.rstrip("/")
        if api_url == "https://openrouter.ai/api":
            api_url = "https://openrouter.ai/api/v1/chat/completions"
        elif api_url.endswith("/v1"):
            api_url = f"{api_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": site_url,
            "X-Title": ".",
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.3,
        }
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        if api_url == 'https://api.openai.com/v1/chat/completions':
            if 'min_p' in payload:
                del payload['min_p']

        if model in ['openai/gpt-oss-120b', 'openai/gpt-oss-20b']:
            payload['provider'] =  {
                "order": [
                    "DeepInfra"
                ],
                "allow_fallbacks": False
            }
            payload['reasoning'] = {
                "effort": "low",
            }
        if model == "openai/gpt-oss-120b":
            payload['max_tokens'] = 8096 # let it cook
        if model == "o3":
            payload.pop("max_tokens", None)
            payload.pop("temperature", None)
            payload["max_completion_tokens"] = 16000

        if model in ['gpt-5-2025-08-07', 'gpt-5-mini-2025-08-07', 'gpt-5-nano-2025-08-07']:
            payload['reasoning_effort']="minimal"
            #payload['reasoning_effort']="medium"
            payload.pop('max_tokens', None)
            payload["max_completion_tokens"] = 16000
            payload['temperature'] = 1

        if model in ['gpt-5-chat-latest']:
            payload.pop('max_tokens', None)
            payload["max_completion_tokens"] = 16000
            payload['temperature'] = 1
        
        if model == "deepseek/deepseek-r1-0528":
            payload['max_tokens'] = 32000

        if model == "google/gemini-2.5-pro":
            payload['reasoning'] = {
                "max_tokens": 1,
            }
        if model == "openai/o4-mini":
            payload['reasoning'] = {
                "effort": "low",
            }

        if model == "anthropic/claude-sonnet-4.5":
            print('claude low reasoning')
            payload['reasoning'] = {
                "effort": "low",
            }

        if model == "openai/gpt-5.2":
            print('gpt-5.2 none reasoning')
            payload['reasoning'] = {
                "effort": "none",
            }
        
        if api_url.startswith("https://openrouter.ai/api"):
            # Preserve native model reasoning by default (do not force-disable reasoning
            # on OpenRouter reasoning models); legacy opt-in remains available via env var.
            if os.getenv("SPIRAL_DISABLE_OPENROUTER_REASONING") == "1":
                payload["reasoning"] = {"enabled": False}
            elif reasoning_effort:
                payload["reasoning"] = {"effort": reasoning_effort}
            resolved_provider = _resolve_openrouter_provider(model, provider)
            if resolved_provider:
                payload["provider"] = resolved_provider
        elif reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        #if model == "moonshotai/kimi-k2" and api_url == "https://openrouter.ai/api":
        #    payload["provider"] = {
        #        "order": ["Chutes"],     # fast qwen-2-35B
        #        "allow_fallbacks": False,
        #    }
        #print(messages)

        #print_messages(messages)
    
    sem = _MODEL_CONCURRENCY_SEMAPHORES.get(model)
    for attempt in range(max_retries):
        try:
            if sem is not None:
                with sem:
                    resp = requests.post(api_url, headers=headers, json=payload, timeout=timeout)
            else:
                resp = requests.post(api_url, headers=headers, json=payload, timeout=timeout)
            
            # Enhanced instrumentation for non‑2xx responses
            if resp.status_code >= 400:
                try:
                    resp_body = resp.json()
                except ValueError:
                    resp_body = resp.text or "<empty body>"
                logging.error(
                    "HTTP %s from %s\n"
                    "Request payload:\n%s\n"
                    "Response body:\n%s",
                    resp.status_code,
                    api_url,
                    json.dumps(payload, indent=2, ensure_ascii=False),
                    json.dumps(resp_body, indent=2, ensure_ascii=False)
                    if isinstance(resp_body, (dict, list))
                    else resp_body,
                )
            
            resp.raise_for_status()
            data = resp.json()
            
            if "error" in data:
                raise APIError(f"API error: {data['error']}")
            
            if is_anthropic:
                # Parse Anthropic response format
                content_blocks = data.get("content", [])
                if not content_blocks:
                    raise APIError("No content in Anthropic API response")
                
                # Extract text from content blocks
                content = ""
                for block in content_blocks:
                    if block.get("type") == "text":
                        content += block.get("text", "")
                
                if content and content.strip():
                    _record_observed_provider(model, "Anthropic", None, api_url)
                    return content
                
                raise APIError("Received empty content from Anthropic")
            else:
                # Parse OpenAI-style response format
                choices = data.get("choices", [])
                if not choices:
                    raise APIError("No choices in API response")
                
                first_choice = choices[0]
                message = first_choice.get("message", {})
                content = message.get("content", "")

                if '<|reserved_token_163839|>' in content:
                    # this is a kimi-k2 issue that occurs sometimes. retry.
                    raise APIError("Garbage tokens in output")
                
                finish_reason = first_choice.get("finish_reason")
                #if finish_reason == "content_filter":
                #    raise APIError(f"Content filtered by {model}")
                if finish_reason == "length":
                    logging.warning(f"Response truncated due to length limit for {model}")

                actual_provider = data.get("provider")
                sys_fp = data.get("system_fingerprint")
                if actual_provider is not None or sys_fp is not None:
                    sig = (model, actual_provider, sys_fp)
                    with _OPENROUTER_PROVIDER_LOCK:
                        is_new = sig not in _SEEN_PROVIDER_FINGERPRINTS
                        if is_new:
                            _SEEN_PROVIDER_FINGERPRINTS.add(sig)
                    if is_new:
                        logging.info(
                            "Observed endpoint metadata for %s: provider=%s system_fingerprint=%s",
                            model,
                            actual_provider,
                            sys_fp,
                        )
                    else:
                        logging.debug(
                            "Endpoint metadata for %s: provider=%s system_fingerprint=%s",
                            model,
                            actual_provider,
                            sys_fp,
                        )

                if content and content.strip():
                    inferred_provider = actual_provider or (
                        "Featherless" if "featherless.ai" in api_url else None
                    )
                    _record_observed_provider(model, inferred_provider, sys_fp, api_url)
                    return content
                
                raise APIError("Received empty content")
            
        except requests.exceptions.RequestException as req_err:
            logging.warning(f"[{model}] attempt {attempt+1}/{max_retries} failed: {req_err}")
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries: {req_err}") from req_err
            time.sleep(backoff_factor ** attempt)
        except APIError as api_err:
            logging.warning(f"[{model}] attempt {attempt+1}/{max_retries} failed: {api_err}")
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries: {api_err}") from api_err
            time.sleep(backoff_factor ** attempt)
        except Exception as err:
            logging.error(f"Unexpected error during API call for {model}: {err}", exc_info=True)
            if attempt + 1 == max_retries:
                raise APIError(f"Giving up after {max_retries} tries due to unexpected error: {err}") from err
            time.sleep(backoff_factor ** attempt)
    
    raise APIError("Unexpected fall-through in retry loop")
