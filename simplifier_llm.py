import json
import os
import re
import urllib.error
import urllib.request

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
FAST_MODEL = "llama-3.1-8b-instant"
FALLBACK_MODEL = "llama-3.3-70b-versatile"
_context_module = None
_context_load_error = None


def _get_context_module():
    global _context_module, _context_load_error
    if _context_module is not None:
        return _context_module
    if _context_load_error is not None:
        raise RuntimeError(_context_load_error)

    try:
        import contextual_suggestions as context_module

        _context_module = context_module
        return _context_module
    except Exception as exc:
        _context_load_error = str(exc)
        raise RuntimeError(_context_load_error)


def detect_complex_words(text: str, zipf_threshold: float = 4.5):
    # Intentionally delegates to contextual_suggestions for exact detection parity.
    return _get_context_module().detect_complex_words(text, zipf_threshold=zipf_threshold)


def _build_prompt(text: str, word_to_replace: str) -> str:
    return f"""You are an expert lexical simplifier for readers with dyslexia.
Your task is to replace a single complex word with a simpler, everyday synonym.

RULES:
1. Provide EXACTLY ONE strictly synonymous word.
2. The word MUST perfectly fit the grammar and context of the original sentence.
3. DO NOT rewrite the sentence.
4. DO NOT provide definitions or punctuation.
5. If the word is already simple or highly specific with no good synonym (like 'photosynthesis'), return the original word.

Original Sentence: "{text}"
Complex Word to Replace: "{word_to_replace}"

Simpler Synonym:"""


def _call_groq_model(prompt: str, api_key: str, model: str):
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "Mozilla/5.0",
    }
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 8,
    }
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as response:
        result = json.loads(response.read().decode("utf-8"))
        return result["choices"][0]["message"]["content"].strip()


def get_llm_suggestions(text, word_to_replace, api_key=None, provider="groq"):
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        return []
    if provider != "groq":
        return []

    prompt = _build_prompt(text, word_to_replace)
    last_http_error = None

    for model in (FAST_MODEL, FALLBACK_MODEL):
        try:
            raw = _call_groq_model(prompt, api_key, model)
            suggestion = re.sub(r"[^a-zA-Z\s]", "", raw).strip().lower()
            if (
                suggestion
                and suggestion.isalpha()
                and " " not in suggestion
                and suggestion != word_to_replace.lower()
            ):
                return [suggestion]
            return []
        except urllib.error.HTTPError as e:
            last_http_error = e
            # If model is unavailable/forbidden, try fallback.
            if e.code in (400, 403, 404, 429):
                continue
            return []
        except Exception:
            return []

    if last_http_error is not None:
        return []
    return []


def simplify_text_llm_end_to_end(text, api_key=None, max_words=25):
    complex_words = detect_complex_words(text)
    if not complex_words:
        return text

    simplified_text = text
    limited_words = complex_words[: max(1, int(max_words))]

    for c_word in limited_words:
        suggestions = get_llm_suggestions(simplified_text, c_word, api_key=api_key)
        if suggestions:
            best_synonym = suggestions[0]
            simplified_text = re.sub(
                r"\b%s\b" % re.escape(c_word),
                best_synonym,
                simplified_text,
                flags=re.IGNORECASE,
            )
    return simplified_text


if __name__ == "__main__":
    sample = "The physician prescribed a comprehensive regimen to alleviate the chronic symptoms."
    print(simplify_text_llm_end_to_end(sample))
