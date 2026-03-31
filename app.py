import re
import os
import json
import hashlib
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyphen
from flask import Flask, jsonify, render_template, request, send_from_directory

app = Flask(__name__)
dic = pyphen.Pyphen(lang="en")
_llm_module = None
_llm_load_error = None
PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_PATH = PROJECT_ROOT / "llm_cache.json"
MAX_LLM_WORKERS = 3
_cache_lock = threading.Lock()
_cache_dirty = False


def _load_cache():
    if not CACHE_PATH.exists():
        return {}
    try:
        with open(CACHE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


_suggestion_cache = _load_cache()


def _cache_key(text: str, word: str) -> str:
    digest = hashlib.sha256(f"{text.lower()}||{word.lower()}".encode("utf-8")).hexdigest()
    return digest


def _persist_cache_if_dirty():
    global _cache_dirty
    with _cache_lock:
        if not _cache_dirty:
            return
        temp_path = CACHE_PATH.with_suffix(".json.tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(_suggestion_cache, f, ensure_ascii=False)
        os.replace(temp_path, CACHE_PATH)
        _cache_dirty = False


def preserve_case(source_word: str, replacement_word: str) -> str:
    if source_word.isupper():
        return replacement_word.upper()
    if source_word.istitle():
        return replacement_word.title()
    return replacement_word.lower()


def get_llm_module():
    global _llm_module, _llm_load_error
    if _llm_module is not None:
        return _llm_module
    if _llm_load_error is not None:
        raise RuntimeError(_llm_load_error)

    try:
        import simplifier_llm as llm

        _llm_module = llm
        return _llm_module
    except Exception as exc:
        _llm_load_error = str(exc)
        raise RuntimeError(_llm_load_error)


def _normalize_max_words(value, default=5):
    if value is None:
        return None
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = default
    return max(1, min(count, 500))


def _get_cached_suggestions(text: str, word: str):
    key = _cache_key(text, word)
    with _cache_lock:
        return _suggestion_cache.get(key)


def _set_cached_suggestions(text: str, word: str, suggestions: list):
    global _cache_dirty
    key = _cache_key(text, word)
    with _cache_lock:
        if len(_suggestion_cache) > 5000:
            _suggestion_cache.clear()
        _suggestion_cache[key] = suggestions
        _cache_dirty = True


def _fetch_suggestion_for_word(llm_module, text: str, word: str, api_key: str):
    try:
        suggestions = llm_module.get_llm_suggestions(text, word, api_key=api_key)
        return word, suggestions or []
    except Exception:
        return word, []


def _prefetch_suggestions_parallel(llm_module, text: str, words: list, api_key: str):
    results = {}
    missing_words = []

    for word in words:
        cached = _get_cached_suggestions(text, word)
        if cached is None:
            missing_words.append(word)
        else:
            results[word] = cached

    if missing_words:
        workers = min(MAX_LLM_WORKERS, len(missing_words))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(_fetch_suggestion_for_word, llm_module, text, word, api_key): word
                for word in missing_words
            }
            for future in as_completed(futures):
                word, suggestions = future.result()
                results[word] = suggestions
                _set_cached_suggestions(text, word, suggestions)
        _persist_cache_if_dirty()

    return results


def analyze_and_simplify_text(llm_module, text: str, api_key: str | None, max_words: int):
    analyses = []
    replacements = []
    edits = []

    complex_words = llm_module.detect_complex_words(text)
    if max_words is not None:
        complex_words = complex_words[:max_words]

    suggestions_by_word = _prefetch_suggestions_parallel(llm_module, text, complex_words, api_key)
    for word in complex_words:
        pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if not matches:
            continue

        suggestions = suggestions_by_word.get(word, [])
        simpler_alternatives = suggestions[:4] if suggestions else []
        simpler = suggestions[0] if suggestions else None

        for match in matches:
            found_word = text[match.start() : match.end()]
            analyses.append(
                {
                    "word": found_word,
                    "start": match.start(),
                    "end": match.end(),
                    "syllables": dic.inserted(found_word),
                    "simpler_alternatives": simpler_alternatives,
                }
            )

            if simpler:
                replacement_word = preserve_case(found_word, simpler)
                if replacement_word.lower() != found_word.lower():
                    replacements.append(
                        {
                            "original": found_word,
                            "replaced_with": replacement_word,
                        }
                    )
                    edits.append((match.start(), match.end(), replacement_word))
    edits.sort(key=lambda x: x[0])
    cursor = 0
    simplified_parts = []
    for start, end, replacement_word in edits:
        if start < cursor:
            continue
        simplified_parts.append(text[cursor:start])
        simplified_parts.append(replacement_word)
        cursor = end
    simplified_parts.append(text[cursor:])

    simplified_text = "".join(simplified_parts)
    analyses.sort(key=lambda x: x["start"])
    return analyses, simplified_text, replacements


@app.get("/")
def home():
    return render_template("index.html")


@app.get("/assets/fonts/<path:filename>")
def fonts(filename):
    return send_from_directory(PROJECT_ROOT / "static" / "fonts", filename)


@app.post("/api/simplify")
@app.post("/analyze")
def simplify():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    api_key = (payload.get("api_key") or os.environ.get("GROQ_API_KEY") or "").strip()
    max_words = _normalize_max_words(payload.get("max_words"), default=25)
    if not text:
        return jsonify({"error": "Please enter some text first."}), 400
    if not api_key:
        return jsonify({"error": "Missing GROQ_API_KEY. Set it in environment or send api_key in request body."}), 400

    try:
        llm_module = get_llm_module()
    except RuntimeError as exc:
        return jsonify({"error": f"Model failed to load: {exc}"}), 500

    try:
        analyses, simplified_text, replacements = analyze_and_simplify_text(llm_module, text, api_key, max_words)
        return jsonify(
            {
                "original_text": text,
                "analysis": analyses,
                "simplified_text": simplified_text,
                "replacements": replacements,
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Simplification failed: {exc}"}), 500


if __name__ == "__main__":
    app.run(debug=False, use_reloader=False, host="127.0.0.1", port=5000)
