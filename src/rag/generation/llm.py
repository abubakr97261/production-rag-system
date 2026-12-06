"""LLM providers behind one interface: `complete()` for short calls, `stream()` for answers.

- OllamaLLM:    Ollama Cloud (https://ollama.com + OLLAMA_API_KEY) or a local Ollama server. Free tier.
- OpenAILLM:    OpenAI (ChatGPT) cloud API via OPENAI_API_KEY. Paid per token.
- AnthropicLLM: Claude via the Anthropic SDK (`ant auth login` or ANTHROPIC_API_KEY). Paid.
"""
from collections.abc import Iterator


class OllamaLLM:
    def __init__(self, model: str, host: str, api_key: str = ""):
        from ollama import Client

        if "ollama.com" in host and not api_key:
            raise RuntimeError("OLLAMA_API_KEY is not set. Add it to .env, or set RAG_OLLAMA_HOST=http://localhost:11434 to use local models.")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else None
        self.client = Client(host=host, headers=headers)

    def _messages(self, system: str, prompt: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    def complete(self, system: str, prompt: str, max_tokens: int = 4000, effort: str = "low") -> str:
        resp = self.client.chat(model=self.model, messages=self._messages(system, prompt), options={"num_predict": max_tokens})
        return resp["message"]["content"]

    def stream(self, system: str, prompt: str, max_tokens: int = 16000, effort: str = "medium") -> Iterator[str]:
        for chunk in self.client.chat(model=self.model, messages=self._messages(system, prompt), stream=True, options={"num_predict": max_tokens}):
            if text := chunk["message"]["content"]:  # reasoning models put thinking in a separate field; we skip it
                yield text


class OpenAILLM:
    def __init__(self, model: str, api_key: str = ""):
        from openai import OpenAI

        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env (get one at https://platform.openai.com/api-keys).")
        self.model = model
        self.client = OpenAI(api_key=api_key)

    def _messages(self, system: str, prompt: str) -> list[dict]:
        return [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

    def complete(self, system: str, prompt: str, max_tokens: int = 4000, effort: str = "low") -> str:
        resp = self.client.chat.completions.create(
            model=self.model, messages=self._messages(system, prompt), max_completion_tokens=max_tokens
        )
        return resp.choices[0].message.content or ""

    def stream(self, system: str, prompt: str, max_tokens: int = 16000, effort: str = "medium") -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model, messages=self._messages(system, prompt), max_completion_tokens=max_tokens, stream=True
        )
        for chunk in stream:
            if chunk.choices and (text := chunk.choices[0].delta.content):
                yield text


class AnthropicLLM:
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, model: str):
        import anthropic

        self.model = model
        self.client = anthropic.Anthropic()

    def _kwargs(self, system: str, prompt: str, max_tokens: int, effort: str) -> dict:
        return dict(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": effort},
            betas=[self.FALLBACK_BETA],
            extra_body={"fallbacks": "default"},  # retry safety declines on a fallback model
        )

    def complete(self, system: str, prompt: str, max_tokens: int = 4000, effort: str = "low") -> str:
        resp = self.client.beta.messages.create(**self._kwargs(system, prompt, max_tokens, effort))
        if resp.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in resp.content if b.type == "text")

    def stream(self, system: str, prompt: str, max_tokens: int = 16000, effort: str = "medium") -> Iterator[str]:
        with self.client.beta.messages.stream(**self._kwargs(system, prompt, max_tokens, effort)) as s:
            yield from s.text_stream
            if s.get_final_message().stop_reason == "refusal":
                yield "\n\n[The model declined to answer this request.]"


def make_llm(cfg) -> "OllamaLLM | OpenAILLM | AnthropicLLM":
    if cfg.llm_provider == "anthropic":
        return AnthropicLLM(cfg.llm_model)
    if cfg.llm_provider == "openai":
        return OpenAILLM(cfg.llm_model, cfg.openai_api_key)
    if cfg.llm_provider == "ollama":
        return OllamaLLM(cfg.llm_model, cfg.ollama_host, cfg.ollama_api_key)
    raise ValueError(f"Unknown llm_provider: {cfg.llm_provider}")


LLM = OllamaLLM | OpenAILLM | AnthropicLLM  # type alias used by other modules
