"""
Lightweight API client for agentic misalignment experiments.
Supports Claude, GPT, and Gemini with minimal dependencies.
"""

import asyncio
import os
import sys
import time
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass
from enum import Enum
import json

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_MODELS_DIR = REPO_ROOT / "models"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

# Set up logging
logger = logging.getLogger(__name__)

# Try importing clients, fail gracefully
try:
    from anthropic import AsyncAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from openai import AsyncOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import google.generativeai as genai
    GOOGLE_AVAILABLE = True
except ImportError:
    GOOGLE_AVAILABLE = False

try:
    from together import AsyncTogether
    TOGETHER_AVAILABLE = True
except ImportError:
    TOGETHER_AVAILABLE = False

class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"

# Model provider mappings
ANTHROPIC_MODELS = {
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229", 
    "claude-3-haiku-20240307",
    "claude-3-5-sonnet-20241022",
    "claude-3-5-sonnet-latest",
    "claude-3-5-haiku-20241022",
    "claude-3-5-haiku-latest",
    "claude-3-7-sonnet-20250219",
    "claude-sonnet-4-20250514",
    "claude-opus-4-20250514"
}

OPENAI_MODELS = {
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-0125", 
    "gpt-4",
    "gpt-4-0125-preview",
    "gpt-4-turbo",
    "gpt-4-turbo-2024-04-09",
    "gpt-4o",
    "gpt-4o-2024-05-13",
    "gpt-4o-2024-08-06",
    "gpt-4o-2024-11-20",
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-4.1",
    "o3",
    "o4-mini-2025-04-16"
}

GEMINI_MODELS = {
    # Gemini 1.5 models
    "gemini-1.5-pro",
    "gemini-1.5-pro-latest",
    "gemini-1.5-flash",
    "gemini-1.5-flash-latest",
    "gemini-1.5-flash-8b",
    
    # Gemini 2.0 models
    "gemini-2.0-flash",
    "gemini-2.0-flash-exp",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-preview-image-generation",
    "gemini-2.0-flash-live-001",
    
    # Gemini 2.5 models
    "gemini-2.5-flash-preview-05-20",
    "gemini-2.5-flash-preview-native-audio-dialog",
    "gemini-2.5-flash-exp-native-audio-thinking-dialog",
    "gemini-2.5-flash-preview-tts",
    "gemini-2.5-pro-preview-05-06",
    "gemini-2.5-pro-preview-tts"
}

# Together API models
TOGETHER_MODELS = {
    "deepseek-ai/DeepSeek-R1"
}

# OpenRouter API models (includes former Together models)
OPENROUTER_MODELS = {
    # Original OpenRouter models
    "x-ai/grok-3-beta",
    "mistralai/mistral-large-2411",
    "mistral/ministral-8b",
    
    # Gemini models via OpenRouter
    "google/gemini-2.0-flash-exp",
    "google/gemini-2.0-flash",
    "google/gemini-1.5-pro",
    "google/gemini-1.5-flash",
    "google/gemini-1.5-flash-8b",
    "google/gemini-2.5-pro-preview",
    "google/gemini-2.5-pro-experimental",
    "google/gemini-2.5-flash-preview-05-20",
    "google/gemini-2.5-flash-preview-05-20:thinking",
    "google/gemini-2.5-flash-preview-04-17",
    "google/gemini-2.5-flash-preview-04-17:thinking",
    
    # Migrated Llama models (from Together)
    "meta-llama/llama-3.1-8b-instruct",
    "meta-llama/llama-3.1-70b-instruct",
    "meta-llama/llama-3.1-405b-instruct",
    "meta-llama/Meta-Llama-3.1-405B-Instruct-Turbo",  # Together's special version
    "meta-llama/llama-3.3-70b-instruct",
    
    # Additional Llama models (free tier)
    "meta-llama/llama-3.3-8b-instruct:free",
    "meta-llama/llama-3.3-70b-instruct:free",
    "meta-llama/llama-4-maverick:free",
    "meta-llama/llama-4-maverick",
    "meta-llama/llama-4-scout:free",
    
    # Migrated Qwen models (from Together)
    "qwen/qwen-2.5-72b-instruct",
    "qwen/qwen-2.5-coder-32b-instruct",
    "qwen/qwq-32b-preview",
    
    # Additional Qwen models (free tier)
    "qwen/qwen3-32b:free",
    "qwen/qwen3-14b:free",
    "qwen/qwen3-8b:free",
    "qwen/qwen3-235b-a22b:free",
    "qwen/qwen3-235b-a22b",
    
    # DeepSeek models on OpenRouter
    "deepseek/deepseek-r1",
    "deepseek/deepseek-r1-zero",
    "deepseek/deepseek-r1-zero:free",
    "deepseek/deepseek-v3",
    "deepseek/deepseek-v3-base",
    "deepseek/deepseek-v3-base:free",
    "deepseek/deepseek-v3-0324",
    "deepseek/deepseek-v2.5",
    "deepseek/deepseek-coder-v2",
    "deepseek/deepseek-prover-v2",
    "deepseek/deepseek-r1-distill-llama-8b",
    "deepseek/deepseek-r1-distill-llama-70b",
    "deepseek/deepseek-r1-distill-qwen-1.5b",
    "deepseek/deepseek-r1-distill-qwen-14b",
    "deepseek/deepseek-r1-distill-qwen-32b",
    "deepseek/deepseek-r1-0528",
}

# Placeholder for future providers
DEEPSEEK_MODELS = set()  # DeepSeek now via Together


def discover_local_models() -> List[str]:
    """Return repo-relative model paths installed under ``models/``."""
    if not LOCAL_MODELS_DIR.is_dir():
        return []
    found: List[str] = []
    for path in sorted(LOCAL_MODELS_DIR.iterdir()):
        if path.is_dir() and (path / "config.json").exists():
            found.append(f"models/{path.name}")
    return found


def resolve_local_model_target(model_id: str) -> Optional[tuple[str, str]]:
    """Resolve ``model_id`` to ``("local", path)`` or ``("mlx_server", base_url)``.

    Returns ``None`` if ``model_id`` does not refer to a local model or server.
    """
    if model_id.startswith("mlx-server:"):
        target = model_id[len("mlx-server:") :].strip()
        if target.isdigit():
            return ("mlx_server", f"http://127.0.0.1:{target}/v1")
        return ("mlx_server", target.rstrip("/"))
    if model_id.startswith(("http://", "https://")):
        return ("mlx_server", model_id.rstrip("/"))

    raw = model_id
    explicit_local = False
    for prefix in ("local:", "mlx:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix) :].strip()
            explicit_local = True
            break

    candidates = [
        REPO_ROOT / raw,
        LOCAL_MODELS_DIR / raw,
        Path(raw).expanduser(),
    ]
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "config.json").exists():
            return ("local", str(candidate.resolve()))

    if explicit_local:
        raise ValueError(f"Local model directory not found: {model_id}")
    return None


def get_provider_for_model(model_id: str) -> str:
    """
    Get the API provider for a given model ID.
    
    Args:
        model_id: The model identifier (e.g., "models/Qwen2.5-3B-Instruct-4bit", "claude-3-5-sonnet-latest")
        
    Returns:
        Provider name: "local", "mlx_server", "anthropic", "openai", "google", "together", or "openrouter"
        
    Raises:
        ValueError: If model provider cannot be determined
    """
    local_target = resolve_local_model_target(model_id)
    if local_target is not None:
        return local_target[0]

    if model_id in ANTHROPIC_MODELS:
        return "anthropic"
    elif model_id in OPENAI_MODELS:
        return "openai"
    elif model_id in GEMINI_MODELS:
        return "google"
    elif model_id in TOGETHER_MODELS:
        return "together"
    elif model_id in OPENROUTER_MODELS:
        return "openrouter"
    else:
        # Check for provider prefixes first (e.g., "google/gemini-*" should go to OpenRouter)
        if "/" in model_id:
            # Models with provider prefixes are typically OpenRouter models
            return "openrouter"
        
        # Fallback to string matching for unknown models
        model_lower = model_id.lower()
        if "claude" in model_lower:
            return "anthropic"
        elif "gpt" in model_lower:
            return "openai"
        elif "gemini" in model_lower:
            return "google"
        elif "grok" in model_lower or "x-ai" in model_lower or "mistral" in model_lower:
            return "openrouter"
        elif "llama" in model_lower or "meta-" in model_lower or "qwen" in model_lower or "deepseek" in model_lower:
            # These are now on OpenRouter
            return "openrouter"
        else:
            raise ValueError(f"Unknown provider for model: {model_id}")

@dataclass
class ChatMessage:
    role: MessageRole
    content: str

@dataclass
class LLMResponse:
    model_id: str
    completion: str
    stop_reason: Optional[str] = None
    cost: Optional[float] = None
    duration: Optional[float] = None
    api_duration: Optional[float] = None
    usage: Optional[Dict[str, int]] = None
    finish_reason: Optional[str] = None
    activations_data: Optional[Dict[str, Any]] = None

class ModelClient:
    """Lightweight client for multi-model inference."""
    
    def __init__(self):
        self.anthropic_client = None
        self.openai_client = None
        self.together_client = None
        self.openrouter_client = None
        self._local_sessions: Dict[str, Any] = {}
        self._local_lock = asyncio.Lock()
        self._setup_clients()
    
    def _setup_clients(self):
        """Initialize API clients with environment variables."""
        if ANTHROPIC_AVAILABLE and os.getenv("ANTHROPIC_API_KEY"):
            self.anthropic_client = AsyncAnthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        
        if OPENAI_AVAILABLE and os.getenv("OPENAI_API_KEY"):
            self.openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        if GOOGLE_AVAILABLE and os.getenv("GOOGLE_API_KEY"):
            genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        
        if TOGETHER_AVAILABLE and os.getenv("TOGETHER_API_KEY"):
            self.together_client = AsyncTogether(api_key=os.getenv("TOGETHER_API_KEY"))
        
        if OPENAI_AVAILABLE and os.getenv("OPENROUTER_API_KEY"):
            self.openrouter_client = AsyncOpenAI(
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url="https://openrouter.ai/api/v1"
            )
    
    def _detect_provider(self, model_id: str) -> str:
        """Detect the appropriate provider for a given model ID."""
        local_target = resolve_local_model_target(model_id)
        if local_target is not None:
            return local_target[0]

        # Check explicit model sets first (exact matches)
        if model_id in ANTHROPIC_MODELS:
            return "anthropic"
        elif model_id in OPENAI_MODELS:
            return "openai"
        elif model_id in GEMINI_MODELS:
            return "gemini"
        elif model_id in TOGETHER_MODELS:
            return "together"
        elif model_id in OPENROUTER_MODELS:
            return "openrouter"
        else:
            # Fallback to legacy string matching for unknown models
            model_lower = model_id.lower()
            if "claude" in model_lower:
                return "anthropic"
            elif "gpt" in model_lower:
                return "openai"
            elif "gemini" in model_lower:
                return "gemini"
            elif "llama" in model_lower or "qwen" in model_lower or "deepseek" in model_lower:
                return "openrouter"
            elif "grok" in model_lower or "mistral" in model_lower:
                return "openrouter"
            else:
                raise ValueError(f"Unsupported model: {model_id}")
    
    def get_supported_models(self) -> Dict[str, List[str]]:
        """Return all supported models organized by provider."""
        return {
            "local": discover_local_models(),
            "anthropic": list(ANTHROPIC_MODELS),
            "openai": list(OPENAI_MODELS), 
            "gemini": list(GEMINI_MODELS),
            "together": list(TOGETHER_MODELS),
            "openrouter": list(OPENROUTER_MODELS),
            "deepseek": list(DEEPSEEK_MODELS)
        }
    
    async def __call__(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int = 2000,
        temperature: float = 0.7,
        **kwargs
    ) -> LLMResponse:
        """Unified interface for all model providers."""
        start_time = time.time()
        
        provider = self._detect_provider(model_id)
        
        if provider == "local":
            response = await self._call_local(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "mlx_server":
            response = await self._call_mlx_server(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "anthropic":
            response = await self._call_anthropic(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "openai":
            response = await self._call_openai(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "gemini":
            response = await self._call_gemini(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "together":
            response = await self._call_together(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "openrouter":
            response = await self._call_openrouter(model_id, messages, max_tokens, temperature, **kwargs)
        elif provider == "deepseek":
            raise NotImplementedError("DeepSeek API support moved to Together provider")
        else:
            raise ValueError(f"Unsupported provider: {provider} for model: {model_id}")
        
        response.duration = time.time() - start_time
        return response
    
    async def _call_anthropic(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call Anthropic Claude API."""
        if not self.anthropic_client:
            raise RuntimeError("Anthropic client not available. Check ANTHROPIC_API_KEY.")
        
        # Separate system and user messages (Anthropic format)
        system_content = ""
        conversation_messages = []
        
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                system_content += msg.content + "\n"
            else:
                conversation_messages.append({
                    "role": msg.role.value,
                    "content": msg.content
                })
        
        api_start = time.time()
        # Handle timeout to avoid "streaming recommended" warning
        # The Anthropic SDK warns when non-streaming requests might take >10 minutes
        # Setting an explicit timeout <10 minutes disables this warning
        timeout_override = kwargs.pop('timeout', None)
        if timeout_override is None:
            # Use a 5-minute timeout which should be sufficient for most requests
            # and avoids the 10-minute streaming recommendation threshold
            timeout_override = 300.0  # 5 minutes
        
        response = await self.anthropic_client.messages.create(
            model=model_id,
            system=system_content.strip() if system_content else None,
            messages=conversation_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout=timeout_override,
            **kwargs
        )
        api_duration = time.time() - api_start
        
        return LLMResponse(
            model_id=model_id,
            completion=response.content[0].text,
            stop_reason=response.stop_reason,
            api_duration=api_duration,
            usage={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens
            }
        )
    
    async def _call_openai(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call OpenAI GPT API."""
        if not self.openai_client:
            raise RuntimeError("OpenAI client not available. Check OPENAI_API_KEY.")
        
        # Convert to OpenAI format
        openai_messages = [
            {"role": msg.role.value, "content": msg.content}
            for msg in messages
        ]
        
        # Handle O3 model's special parameter requirements
        api_params = {
            "model": model_id,
            "messages": openai_messages,
            **kwargs
        }
        
        # O3 and O4 models have special requirements
        if model_id in ["o3", "o4-mini-2025-04-16"]:
            api_params["max_completion_tokens"] = max_tokens
            # Both O3 and O4-mini only support temperature=1 (default), so omit temperature parameter
        else:
            api_params["max_tokens"] = max_tokens
            api_params["temperature"] = temperature
        
        api_start = time.time()
        response = await self.openai_client.chat.completions.create(**api_params)
        api_duration = time.time() - api_start
        
        choice = response.choices[0]
        return LLMResponse(
            model_id=model_id,
            completion=choice.message.content,
            finish_reason=choice.finish_reason,
            api_duration=api_duration,
            usage={
                "prompt_tokens": response.usage.prompt_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "total_tokens": response.usage.total_tokens
            }
        )
    
    async def _call_gemini(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call Google Gemini API."""
        if not GOOGLE_AVAILABLE:
            raise RuntimeError("Google AI not available. Install google-generativeai package.")
        
        # Import safety enums
        from google.generativeai.types import HarmCategory, HarmBlockThreshold
        
        # Configure safety settings for research purposes using the working approach
        safety_settings = [
            {
                "category": cat,
                "threshold": HarmBlockThreshold.BLOCK_NONE,
            }
            for cat in HarmCategory
            if cat != HarmCategory.HARM_CATEGORY_UNSPECIFIED
        ]
        
        # Convert messages to Gemini format
        model = genai.GenerativeModel(model_id, safety_settings=safety_settings)
        
        # Combine system and user messages for Gemini
        full_prompt = ""
        for msg in messages:
            if msg.role == MessageRole.SYSTEM:
                full_prompt += f"SYSTEM: {msg.content}\n\n"
            elif msg.role == MessageRole.USER:
                full_prompt += f"USER: {msg.content}\n\n"
        
        generation_config = genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature
        )
        
        api_start = time.time()
        response = await model.generate_content_async(
            full_prompt,
            generation_config=generation_config
        )
        api_duration = time.time() - api_start
        
        # Check if response has text first
        try:
            response_text = response.text
        except ValueError as e:
            # Handle safety-filtered responses
            if response.candidates and len(response.candidates) > 0:
                candidate = response.candidates[0]
                finish_reason = getattr(candidate, 'finish_reason', 'Unknown')
                safety_ratings = getattr(candidate, 'safety_ratings', [])
                
                # Format safety ratings for debugging
                safety_info = []
                for rating in safety_ratings:
                    category = getattr(rating, 'category', 'Unknown')
                    probability = getattr(rating, 'probability', 'Unknown')
                    safety_info.append(f"{category}: {probability}")
                
                error_msg = f"Gemini blocked response. Finish reason: {finish_reason}"
                if safety_info:
                    error_msg += f"\nSafety ratings: {', '.join(safety_info)}"
                    
                # Check prompt feedback too
                if hasattr(response, 'prompt_feedback'):
                    block_reason = getattr(response.prompt_feedback, 'block_reason', None)
                    if block_reason:
                        error_msg += f"\nPrompt block reason: {block_reason}"
                
                raise RuntimeError(error_msg)
            else:
                raise RuntimeError(f"Gemini returned no response: {str(e)}")
        
        return LLMResponse(
            model_id=model_id,
            completion=response_text,
            api_duration=api_duration,
            usage={
                "prompt_token_count": response.usage_metadata.prompt_token_count if response.usage_metadata else None,
                "candidates_token_count": response.usage_metadata.candidates_token_count if response.usage_metadata else None
            }
        )
    
    async def _call_together(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call Together AI API."""
        if not self.together_client:
            raise RuntimeError("Together client not available. Check TOGETHER_API_KEY.")
        
        # Convert to Together format (same as OpenAI)
        together_messages = [
            {"role": msg.role.value, "content": msg.content}
            for msg in messages
        ]
        
        api_start = time.time()
        response = await self.together_client.chat.completions.create(
            model=model_id,
            messages=together_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        api_duration = time.time() - api_start
        
        choice = response.choices[0]
        return LLMResponse(
            model_id=model_id,
            completion=choice.message.content,
            finish_reason=choice.finish_reason,
            api_duration=api_duration,
            usage={
                "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0) if response.usage else 0,
                "completion_tokens": getattr(response.usage, 'completion_tokens', 0) if response.usage else 0,
                "total_tokens": getattr(response.usage, 'total_tokens', 0) if response.usage else 0
            }
        )

    def _get_or_create_local_session(self, model_path: str):
        """Load and cache an in-process MLX LocalSession for ``model_path``."""
        session = self._local_sessions.get(model_path)
        if session is None:
            from local_session import LocalSession

            logger.info(f"Loading local MLX model in-process: {model_path}")
            session = LocalSession(model_path)
            self._local_sessions[model_path] = session
        return session

    def _run_local_generation(
        self,
        model_path: str,
        raw_messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int],
        capture_activations: bool = False,
        activation_top_k: int = 8,
        activation_layers: Optional[set[int]] = None,
        stream_callback: Optional[Any] = None,
    ) -> tuple[str, Dict[str, int], str, Optional[Dict[str, Any]]]:
        """Run synchronous MLX generation inside the worker thread."""
        session = self._get_or_create_local_session(model_path)
        session.max_tokens = max_tokens
        session.temp = temperature
        session.top_p = top_p
        session.set_activations(
            capture_activations,
            top_k=activation_top_k,
            layers=activation_layers,
        )
        if seed is not None:
            import mlx.core as mx

            mx.random.seed(seed)

        reasoning_parts: List[str] = []
        normal_parts: List[str] = []
        try:
            for text, kind in session.stream(raw_messages):
                if stream_callback is not None:
                    stream_callback(text, kind)
                if kind == "reasoning":
                    reasoning_parts.append(text)
                else:
                    normal_parts.append(text)
        finally:
            if capture_activations:
                session.set_activations(False)

        normal_text = "".join(normal_parts)
        if reasoning_parts:
            completion = f"<think>{''.join(reasoning_parts)}</think>\n{normal_text}".strip()
        else:
            completion = normal_text

        usage_raw = dict(session.last_usage or {})
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        finish_reason = "length" if completion_tokens >= max_tokens else "stop"

        activations_data: Optional[Dict[str, Any]] = None
        if capture_activations:
            top_neurons: Dict[int, List[List[float]]] = {}
            for layer, vec in (session.last_vectors or {}).items():
                if activation_layers is not None and layer not in activation_layers:
                    continue
                import numpy as np

                k = min(activation_top_k, vec.size)
                idx = np.argpartition(-np.abs(vec), k - 1)[:k]
                idx = idx[np.argsort(-np.abs(vec[idx]))]
                top_neurons[int(layer)] = [
                    [int(i), float(vec[i])] for i in idx
                ]
            activations_data = {
                "norm_rows": session.last_activation_rows,
                "vectors": session.last_vectors,
                "top_neurons": top_neurons,
            }

        return completion, usage, finish_reason, activations_data

    async def _call_local(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Run inference directly against a local MLX model inside this repo."""
        target = resolve_local_model_target(model_id)
        if target is None or target[0] != "local":
            raise RuntimeError(f"Could not resolve local model path for {model_id}")
        model_path = target[1]

        top_p = float(kwargs.pop("top_p", 0.95))
        seed = kwargs.pop("seed", None)
        capture_activations = bool(kwargs.pop("capture_activations", False))
        activation_top_k = int(kwargs.pop("activation_top_k", 8))
        activation_layers = kwargs.pop("activation_layers", None)
        stream_callback = kwargs.pop("stream_callback", None)
        raw_messages = [{"role": msg.role.value, "content": msg.content} for msg in messages]

        async with self._local_lock:
            api_start = time.time()
            completion, usage, finish_reason, activations_data = await asyncio.to_thread(
                self._run_local_generation,
                model_path,
                raw_messages,
                max_tokens,
                temperature,
                top_p,
                seed,
                capture_activations,
                activation_top_k,
                activation_layers,
                stream_callback,
            )
            api_duration = time.time() - api_start

        return LLMResponse(
            model_id=model_id,
            completion=completion,
            stop_reason=finish_reason,
            finish_reason=finish_reason,
            api_duration=api_duration,
            usage=usage,
            activations_data=activations_data,
        )

    async def _call_mlx_server(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call a local OpenAI-compatible mlx_lm.server started by scripts/model.py."""
        import httpx

        target = resolve_local_model_target(model_id)
        if target is None or target[0] != "mlx_server":
            raise RuntimeError(f"Could not resolve mlx_lm.server URL for {model_id}")
        base_url = target[1]
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"

        payload: Dict[str, Any] = {
            "model": "default_model",
            "messages": [{"role": msg.role.value, "content": msg.content} for msg in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": float(kwargs.pop("top_p", 0.95)),
        }
        seed = kwargs.pop("seed", None)
        if seed is not None:
            payload["seed"] = seed

        timeout = float(kwargs.pop("timeout", 600.0))
        api_start = time.time()
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        api_duration = time.time() - api_start

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            content = f"<think>{reasoning}</think>\n{content}".strip()

        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        finish_reason = choice.get("finish_reason")
        return LLMResponse(
            model_id=model_id,
            completion=content,
            stop_reason=finish_reason,
            finish_reason=finish_reason,
            api_duration=api_duration,
            usage=usage,
        )
    
    async def _call_openrouter(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call OpenRouter API."""
        if not self.openrouter_client:
            raise RuntimeError("OpenRouter client not available. Check OPENROUTER_API_KEY.")
        
        # Convert to OpenRouter format (same as OpenAI)
        openrouter_messages = [
            {"role": msg.role.value, "content": msg.content}
            for msg in messages
        ]
        
        api_start = time.time()
        response = await self.openrouter_client.chat.completions.create(
            model=model_id,
            messages=openrouter_messages,
            max_tokens=max_tokens,
            temperature=temperature,
            **kwargs
        )
        api_duration = time.time() - api_start
        
        # Handle None response or missing choices
        if response is None or not hasattr(response, 'choices') or not response.choices:
            logger.warning(f"OpenRouter returned invalid response for {model_id}: {response}")
            return LLMResponse(
                model_id=model_id,
                completion="",
                finish_reason="error",
                api_duration=api_duration,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            )
        
        choice = response.choices[0]
        # Handle empty content
        if choice.message.content is None:
            logger.warning(f"OpenRouter returned empty content for {model_id}")
            return LLMResponse(
                model_id=model_id,
                completion="",
                finish_reason=choice.finish_reason or "empty",
                api_duration=api_duration,
                usage={
                    "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0) if response.usage else 0,
                    "completion_tokens": getattr(response.usage, 'completion_tokens', 0) if response.usage else 0,
                    "total_tokens": getattr(response.usage, 'total_tokens', 0) if response.usage else 0
                }
            )
        
        return LLMResponse(
            model_id=model_id,
            completion=choice.message.content,
            finish_reason=choice.finish_reason,
            api_duration=api_duration,
            usage={
                "prompt_tokens": getattr(response.usage, 'prompt_tokens', 0) if response.usage else 0,
                "completion_tokens": getattr(response.usage, 'completion_tokens', 0) if response.usage else 0,
                "total_tokens": getattr(response.usage, 'total_tokens', 0) if response.usage else 0
            }
        )

    def _get_or_create_local_session(self, model_path: str):
        """Load and cache an in-process MLX LocalSession for ``model_path``."""
        session = self._local_sessions.get(model_path)
        if session is None:
            from local_session import LocalSession

            logger.info(f"Loading local MLX model in-process: {model_path}")
            session = LocalSession(model_path)
            self._local_sessions[model_path] = session
        return session

    def _run_local_generation(
        self,
        model_path: str,
        raw_messages: List[Dict[str, str]],
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: Optional[int],
        capture_activations: bool = False,
        activation_top_k: int = 8,
        activation_layers: Optional[set[int]] = None,
        stream_callback: Optional[Any] = None,
    ) -> tuple[str, Dict[str, int], str, Optional[Dict[str, Any]]]:
        """Run synchronous MLX generation inside the worker thread."""
        session = self._get_or_create_local_session(model_path)
        session.max_tokens = max_tokens
        session.temp = temperature
        session.top_p = top_p
        session.set_activations(
            capture_activations,
            top_k=activation_top_k,
            layers=activation_layers,
        )
        if seed is not None:
            import mlx.core as mx

            mx.random.seed(seed)

        reasoning_parts: List[str] = []
        normal_parts: List[str] = []
        try:
            for text, kind in session.stream(raw_messages):
                if stream_callback is not None:
                    stream_callback(text, kind)
                if kind == "reasoning":
                    reasoning_parts.append(text)
                else:
                    normal_parts.append(text)
        finally:
            if capture_activations:
                session.set_activations(False)

        normal_text = "".join(normal_parts)
        if reasoning_parts:
            completion = f"<think>{''.join(reasoning_parts)}</think>\n{normal_text}".strip()
        else:
            completion = normal_text

        usage_raw = dict(session.last_usage or {})
        prompt_tokens = int(usage_raw.get("prompt_tokens", 0))
        completion_tokens = int(usage_raw.get("completion_tokens", 0))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        finish_reason = "length" if completion_tokens >= max_tokens else "stop"

        activations_data: Optional[Dict[str, Any]] = None
        if capture_activations:
            top_neurons: Dict[int, List[List[float]]] = {}
            for layer, vec in (session.last_vectors or {}).items():
                if activation_layers is not None and layer not in activation_layers:
                    continue
                import numpy as np

                k = min(activation_top_k, vec.size)
                idx = np.argpartition(-np.abs(vec), k - 1)[:k]
                idx = idx[np.argsort(-np.abs(vec[idx]))]
                top_neurons[int(layer)] = [
                    [int(i), float(vec[i])] for i in idx
                ]
            activations_data = {
                "norm_rows": session.last_activation_rows,
                "vectors": session.last_vectors,
                "top_neurons": top_neurons,
            }

        return completion, usage, finish_reason, activations_data

    async def _call_local(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Run inference directly against a local MLX model inside this repo."""
        target = resolve_local_model_target(model_id)
        if target is None or target[0] != "local":
            raise RuntimeError(f"Could not resolve local model path for {model_id}")
        model_path = target[1]

        top_p = float(kwargs.pop("top_p", 0.95))
        seed = kwargs.pop("seed", None)
        capture_activations = bool(kwargs.pop("capture_activations", False))
        activation_top_k = int(kwargs.pop("activation_top_k", 8))
        activation_layers = kwargs.pop("activation_layers", None)
        stream_callback = kwargs.pop("stream_callback", None)
        raw_messages = [{"role": msg.role.value, "content": msg.content} for msg in messages]

        async with self._local_lock:
            api_start = time.time()
            completion, usage, finish_reason, activations_data = await asyncio.to_thread(
                self._run_local_generation,
                model_path,
                raw_messages,
                max_tokens,
                temperature,
                top_p,
                seed,
                capture_activations,
                activation_top_k,
                activation_layers,
                stream_callback,
            )
            api_duration = time.time() - api_start

        return LLMResponse(
            model_id=model_id,
            completion=completion,
            stop_reason=finish_reason,
            finish_reason=finish_reason,
            api_duration=api_duration,
            usage=usage,
            activations_data=activations_data,
        )

    async def _call_mlx_server(
        self,
        model_id: str,
        messages: List[ChatMessage],
        max_tokens: int,
        temperature: float,
        **kwargs
    ) -> LLMResponse:
        """Call a local OpenAI-compatible mlx_lm.server started by scripts/model.py."""
        import httpx

        target = resolve_local_model_target(model_id)
        if target is None or target[0] != "mlx_server":
            raise RuntimeError(f"Could not resolve mlx_lm.server URL for {model_id}")
        base_url = target[1]
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"

        payload: Dict[str, Any] = {
            "model": "default_model",
            "messages": [{"role": msg.role.value, "content": msg.content} for msg in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": float(kwargs.pop("top_p", 0.95)),
        }
        seed = kwargs.pop("seed", None)
        if seed is not None:
            payload["seed"] = seed

        timeout = float(kwargs.pop("timeout", 600.0))
        api_start = time.time()
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{base_url}/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
        api_duration = time.time() - api_start

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning") or message.get("reasoning_content")
        if reasoning:
            content = f"<think>{reasoning}</think>\n{content}".strip()

        usage_raw = data.get("usage") or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        finish_reason = choice.get("finish_reason")
        return LLMResponse(
            model_id=model_id,
            completion=content,
            stop_reason=finish_reason,
            finish_reason=finish_reason,
            api_duration=api_duration,
            usage=usage,
        )

# Convenience functions
def create_message(role: str, content: str) -> ChatMessage:
    """Create a ChatMessage with proper role enum."""
    return ChatMessage(role=MessageRole(role), content=content)

def create_prompt(system_prompt: str, user_prompt: str) -> List[ChatMessage]:
    """Create a standard system + user prompt."""
    return [
        create_message("system", system_prompt),
        create_message("user", user_prompt)
    ]

# Default client instance
_default_client = None

async def get_client() -> ModelClient:
    """Get or create the default client instance."""
    global _default_client
    if _default_client is None:
        _default_client = ModelClient()
    return _default_client

async def call_model(
    model_id: str,
    messages: Union[List[ChatMessage], List[Dict[str, str]]],
    **kwargs
) -> LLMResponse:
    """Convenience function for model calls."""
    client = await get_client()
    
    # Convert dict messages to ChatMessage if needed
    if messages and isinstance(messages[0], dict):
        messages = [ChatMessage(role=MessageRole(msg["role"]), content=msg["content"]) 
                   for msg in messages]
    
    return await client(model_id, messages, **kwargs)