import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyphen
from flask import Flask, jsonify, render_template, request, send_from_directory
from contextual_suggestions import (
    detect_complex_words,
    get_simple_suggestions,
)

app = Flask(__name__)
dic = pyphen.Pyphen(lang="en")
PROJECT_ROOT = Path(__file__).resolve().parent


def preserve_case(source_word: str, replacement_word: str) -> str:
    if source_word.isupper():
        return replacement_word.upper()
    if source_word.istitle():
        return replacement_word.title()
    return replacement_word.lower()


def _process_word(text, word):
    """Fetch suggestions for a single complex word (runs in thread pool)."""
    suggestions = get_simple_suggestions(text, word)
    return word, suggestions


def analyze_and_simplify_text(text: str):
    analyses = []
    replacements = []
    edits = []

    complex_words = detect_complex_words(text)
    if not complex_words:
        return analyses, text, replacements

    # Look up all complex words in parallel
    word_suggestions = {}
    with ThreadPoolExecutor(max_workers=min(len(complex_words), 6)) as executor:
        futures = {executor.submit(_process_word, text, word): word for word in complex_words}
        for future in as_completed(futures):
            word, suggestions = future.result()
            if suggestions:
                word_suggestions[word] = suggestions

    for word in complex_words:
        suggestions = word_suggestions.get(word)
        if not suggestions:
            continue

        pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if not matches:
            continue

        simpler = suggestions[0]
        simpler_alternatives = suggestions[:4]

        for match in matches:
            found_word = text[match.start(): match.end()]
            analyses.append(
                {
                    "word": found_word,
                    "start": match.start(),
                    "end": match.end(),
                    "syllables": dic.inserted(found_word),
                    "simpler_alternatives": simpler_alternatives,
                }
            )
            replacement_word = preserve_case(found_word, simpler)
            replacements.append({"original": found_word, "replaced_with": replacement_word})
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
    if not text:
        return jsonify({"error": "Please enter some text first."}), 400

    try:
        analyses, simplified_text, replacements = analyze_and_simplify_text(text)
        return jsonify(
            {
                "original_text": text,
                "analysis": analyses,
                "simplified_text": simplified_text,
                "replacements": replacements,
                "backend": "RoBERTa (Local, Fine-Tuned)"
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Simplification failed: {exc}"}), 500


if __name__ == "__main__":
    print("Starting RoBERTa Backend on http://127.0.0.1:5000")
    app.run(
        debug=True,
        host="127.0.0.1",
        port=5000,
        extra_files=[str(PROJECT_ROOT / "contextual_suggestions.py")]
    )
