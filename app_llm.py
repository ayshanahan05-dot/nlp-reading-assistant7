import re
import os
from pathlib import Path

import pyphen
from flask import Flask, jsonify, render_template, request, send_from_directory
from simplifier_llm import detect_complex_words, get_llm_suggestions

app = Flask(__name__)
dic = pyphen.Pyphen(lang="en")
PROJECT_ROOT = Path(__file__).resolve().parent


def preserve_case(source_word: str, replacement_word: str) -> str:
    if source_word.isupper():
        return replacement_word.upper()
    if source_word.istitle():
        return replacement_word.title()
    return replacement_word.lower()


def analyze_and_simplify_text(text: str, api_key: str):
    analyses = []
    replacements = []
    edits = []

    complex_words = detect_complex_words(text)
    for word in complex_words:
        pattern = re.compile(rf"\b{re.escape(word)}\b", flags=re.IGNORECASE)
        matches = list(pattern.finditer(text))
        if not matches:
            continue

        suggestions = get_llm_suggestions(text, word, api_key=api_key)
        if not suggestions:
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

    if not text:
        return jsonify({"error": "Please enter some text first."}), 400
    if not api_key:
        return jsonify({"error": "Missing GROQ_API_KEY. Set it with: $env:GROQ_API_KEY='your-key'"}), 400

    try:
        analyses, simplified_text, replacements = analyze_and_simplify_text(text, api_key)
        return jsonify(
            {
                "original_text": text,
                "analysis": analyses,
                "simplified_text": simplified_text,
                "replacements": replacements,
                "backend": "Groq (Llama 3.3-70B)"
            }
        )
    except Exception as exc:
        return jsonify({"error": f"Simplification failed: {exc}"}), 500


if __name__ == "__main__":
    print("Starting Groq LLM Backend on http://127.0.0.1:5001")
    print("Make sure to set: $env:GROQ_API_KEY='your-key'")
    app.run(debug=True, host="127.0.0.1", port=5001)
