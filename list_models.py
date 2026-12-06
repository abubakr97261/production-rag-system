"""Check which models your configured provider's key can call: python list_models.py"""
import sys

sys.path.insert(0, "src")
from rag.config import settings  # noqa: E402

PROMPT = [{"role": "user", "content": "Reply with: ok"}]

if settings.llm_provider == "openai":
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    names = sorted(m.id for m in client.models.list() if m.id.startswith(("gpt-", "o")) and "audio" not in m.id and "realtime" not in m.id)
    print(f"{len(names)} chat-capable model IDs on your OpenAI account. Testing each with a tiny request...\n")
    call = lambda n: client.chat.completions.create(model=n, messages=PROMPT, max_completion_tokens=200)
elif settings.llm_provider == "ollama":
    from ollama import Client

    client = Client(host=settings.ollama_host, headers={"Authorization": f"Bearer {settings.ollama_api_key}"} if settings.ollama_api_key else None)
    names = [m.model for m in client.list().models]
    print(f"{len(names)} models listed at {settings.ollama_host}. Testing each with a tiny request...\n")
    call = lambda n: client.chat(model=n, messages=PROMPT, options={"num_predict": 20})
else:
    sys.exit(f"list_models.py supports openai and ollama, not {settings.llm_provider!r}")

for name in names:
    try:
        call(name)
        print(f"  OK      {name}")
    except Exception as e:
        print(f"  DENIED  {name}  ({str(e)[:80]})")
