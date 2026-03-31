const sourceText = document.getElementById("sourceText");
const simplifyButton = document.getElementById("simplifyButton");
const sampleButton = document.getElementById("sampleButton");
const clearButton = document.getElementById("clearButton");
const statusMessage = document.getElementById("statusMessage");
const originalResult = document.getElementById("originalResult");
const simplifiedResult = document.getElementById("simplifiedResult");
const replacementList = document.getElementById("replacementList");
const speakOriginalButton = document.getElementById("speakOriginalButton");
const speakSimplifiedButton = document.getElementById("speakSimplifiedButton");
const stopSpeechButton = document.getElementById("stopSpeechButton");
const fontSizeControl = document.getElementById("fontSizeControl");
const lineHeightControl = document.getElementById("lineHeightControl");
const letterSpacingControl = document.getElementById("letterSpacingControl");
const themeControl = document.getElementById("themeControl");
const fontFamilyControl = document.getElementById("fontFamilyControl");
const speechRateControl = document.getElementById("speechRateControl");
const speechRateValue = document.getElementById("speechRateValue");
const readingRulerControl = document.getElementById("readingRulerControl");
const speedSlowBtn = document.getElementById("speedSlowBtn");
const speedNormalBtn = document.getElementById("speedNormalBtn");
const speedFastBtn = document.getElementById("speedFastBtn");

const sampleText =
    "The esoteric nature of the manuscript perplexed the students, and the professor encouraged them to analyze each complicated paragraph carefully.";
const speechSupported = "speechSynthesis" in window;
let lastAnalyzedText = "";
let lastSimplifiedText = "";
let currentSpeechRate = Number(speechRateControl.value);

function escapeHtml(value) {
    return value
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#39;");
}

function wrapWordText(text) {
    return text
        .split(/([A-Za-z][A-Za-z'’\-]*)/g)
        .map((segment) => {
            if (/^[A-Za-z][A-Za-z'’\-]*$/.test(segment)) {
                const escaped = escapeHtml(segment);
                return `<span class="read-word" data-word="${escaped}" data-syllables="">${escaped}</span>`;
            }
            return escapeHtml(segment);
        })
        .join("");
}

function getSentenceRanges(text) {
    const ranges = [];
    const sentencePattern = /[^.!?]+[.!?]?[\])"']*\s*/g;
    let match;

    while ((match = sentencePattern.exec(text)) !== null) {
        const raw = match[0];
        const startOffset = raw.search(/\S/);
        if (startOffset === -1) {
            continue;
        }

        const trimmed = raw.trimEnd();
        const start = match.index + startOffset;
        const end = match.index + startOffset + trimmed.length;
        ranges.push({ start, end });
    }

    if (!ranges.length && text.trim()) {
        ranges.push({ start: 0, end: text.length });
    }

    return ranges;
}

function attachReadingRuler(surface) {
    surface.addEventListener("mousemove", (event) => {
        if (!readingRulerControl.checked) {
            return;
        }
        const rect = surface.getBoundingClientRect();
        const y = ((event.clientY - rect.top) / rect.height) * 100;
        surface.style.setProperty("--ruler-y", `${Math.max(0, Math.min(100, y))}%`);
    });
}

function applyReadingAssistModes() {
    [originalResult, simplifiedResult].forEach((surface) => {
        surface.classList.toggle("ruler-on", readingRulerControl.checked);
    });
}

function getChunkRanges(text, sentenceStart, sentenceEnd) {
    const sentenceText = text.slice(sentenceStart, sentenceEnd);
    const tokenPattern = /\S+\s*/g;
    const tokens = [];
    let match;

    while ((match = tokenPattern.exec(sentenceText)) !== null) {
        tokens.push({
            start: sentenceStart + match.index,
            end: sentenceStart + match.index + match[0].length,
            value: match[0],
        });
    }

    if (!tokens.length) {
        return [{ start: sentenceStart, end: sentenceEnd }];
    }

    const chunks = [];
    let chunkStart = tokens[0].start;
    let wordCount = 0;

    for (let index = 0; index < tokens.length; index += 1) {
        const token = tokens[index];
        const wordOnly = token.value.trim().replace(/[^A-Za-z]/g, "");
        const endsPhrase = /[,;:)]$/.test(token.value.trim());
        const endsSentence = /[.!?]["')\]]*$/.test(token.value.trim());
        if (wordOnly) {
            wordCount += 1;
        }

        const shouldBreak =
            endsSentence ||
            endsPhrase ||
            wordCount >= 4 ||
            index === tokens.length - 1;

        if (shouldBreak) {
            chunks.push({ start: chunkStart, end: token.end });
            if (index + 1 < tokens.length) {
                chunkStart = tokens[index + 1].start;
                wordCount = 0;
            }
        }
    }

    return chunks;
}

function renderOriginalText(text, analysis) {
    if (!analysis.length) {
        originalResult.classList.add("empty-state");
        originalResult.textContent = "No complex words were found in this passage.";
        return;
    }

    const sentenceRanges = getSentenceRanges(text);
    const parts = [];

    sentenceRanges.forEach((range) => {
        let cursor = range.start;
        const sentenceAnalysis = analysis.filter(
            (item) => item.start >= range.start && item.end <= range.end
        );

        const chunkRanges = getChunkRanges(text, range.start, range.end);
        let chunkIndex = 0;

        parts.push('<span class="sentence">');

        sentenceAnalysis.forEach((item) => {
            while (chunkIndex < chunkRanges.length && cursor < item.start) {
                const chunk = chunkRanges[chunkIndex];
                const chunkEnd = Math.min(chunk.end, item.start);
                if (cursor < chunkEnd) {
                    parts.push(`<span class="chunk">${escapeHtml(text.slice(cursor, chunkEnd))}</span>`);
                    cursor = chunkEnd;
                }
                if (cursor >= chunk.end) {
                    chunkIndex += 1;
                }
            }

            const simpler = item.simpler_alternatives.length
                ? item.simpler_alternatives
                      .map((word) => `<span class="word-chip">${escapeHtml(word)}</span>`)
                      .join("")
                : '<span class="word-chip">No simpler match yet</span>';

            if (cursor < item.start) {
                parts.push(wrapWordText(text.slice(cursor, item.start)));
            }
            const complexWordText = escapeHtml(text.slice(item.start, item.end));
            parts.push(`
                <span class="complex-word-wrap" tabindex="0">
                    <span class="complex-word read-word" data-word="${complexWordText}" data-syllables="${escapeHtml(item.syllables)}">${complexWordText}</span>
                    <span class="word-card" role="tooltip">
                        <span class="card-label">Syllables</span>
                        <span class="card-value">${escapeHtml(item.syllables)}</span>
                        <span class="card-label">Simpler choices</span>
                        <span class="card-value">${simpler}</span>
                        <span class="word-card-actions">
                            <button
                                class="word-speak-button"
                                type="button"
                                data-word="${escapeHtml(text.slice(item.start, item.end))}"
                                data-syllables="${escapeHtml(item.syllables)}"
                                data-simpler="${escapeHtml(item.simpler_alternatives.join(", ") || "No simpler match yet")}"
                            >
                                Speak word
                            </button>
                        </span>
                    </span>
                </span>
            `);
            cursor = item.end;
        });

        while (chunkIndex < chunkRanges.length) {
            const chunk = chunkRanges[chunkIndex];
            const chunkStart = Math.max(cursor, chunk.start);
            if (chunkStart < chunk.end) {
                parts.push(`<span class="chunk">${wrapWordText(text.slice(chunkStart, chunk.end))}</span>`);
            }
            cursor = Math.max(cursor, chunk.end);
            chunkIndex += 1;
        }

        if (cursor < range.end) {
            parts.push(wrapWordText(text.slice(cursor, range.end)));
        }
        parts.push("</span>");
    });

    originalResult.classList.remove("empty-state");
    originalResult.innerHTML = `<p class="reading-text">${parts.join("")}</p>`;
    applyReadingAssistModes();

    originalResult.querySelectorAll(".complex-word-wrap").forEach((node) => {
        node.addEventListener("click", () => {
            originalResult.querySelectorAll(".complex-word-wrap.is-open").forEach((openNode) => {
                if (openNode !== node) {
                    openNode.classList.remove("is-open");
                }
            });
            node.classList.toggle("is-open");
        });
        node.addEventListener("blur", () => {
            window.setTimeout(() => node.classList.remove("is-open"), 120);
        });
    });

    originalResult.querySelectorAll(".word-speak-button").forEach((button) => {
        button.addEventListener("click", (event) => {
            event.stopPropagation();
            const syllables = button.dataset.syllables;
            speakText(syllables || button.dataset.word);
        });
    });
}

function renderSimplifiedText(text) {
    const sentenceRanges = getSentenceRanges(text);
    const parts = sentenceRanges.map((range) => {
        const chunks = getChunkRanges(text, range.start, range.end)
            .map((chunk) => `<span class="chunk">${wrapWordText(text.slice(chunk.start, chunk.end))}</span>`)
            .join("");
        return `<span class="sentence">${chunks}</span>`;
    });
    simplifiedResult.classList.remove("empty-state");
    simplifiedResult.innerHTML = `<p class="reading-text">${parts.join("")}</p>`;
    applyReadingAssistModes();
}

function handleWordSpeechClick(event) {
    const wordNode = event.target.closest(".read-word");
    if (!wordNode) {
        return;
    }
    event.stopPropagation();
    const word = wordNode.dataset.word || "";
    speakText(word);
}

[originalResult, simplifiedResult].forEach((surface) => {
    surface.addEventListener("click", handleWordSpeechClick);
});

function renderReplacements(replacements) {
    if (!replacements.length) {
        replacementList.classList.add("empty-state");
        replacementList.textContent = "No word changes were needed.";
        return;
    }

    replacementList.classList.remove("empty-state");
    replacementList.innerHTML = replacements
        .map(
            (item) => `
                <div class="replacement-pill">
                    <span>${escapeHtml(item.original)}</span>
                    <span class="replacement-arrow">-&gt;</span>
                    <span>${escapeHtml(item.replaced_with)}</span>
                </div>
            `
        )
        .join("");
}

async function analyzeText() {
    const text = sourceText.value.trim();

    if (!text) {
        statusMessage.textContent = "Please add some text first.";
        return;
    }

    simplifyButton.disabled = true;
    statusMessage.textContent = "Analyzing your text.";

    try {
        const response = await fetch("/api/simplify", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ text }),
        });

        const payload = await response.json();

        if (!response.ok) {
            throw new Error(payload.error || "Something went wrong while analyzing the text.");
        }

        renderOriginalText(payload.original_text, payload.analysis);
        renderSimplifiedText(payload.simplified_text);
        renderReplacements(payload.replacements);
        lastAnalyzedText = payload.original_text;
        lastSimplifiedText = payload.simplified_text;
        statusMessage.textContent = "Analysis complete. Hover or tap a highlighted word to open its help card.";
    } catch (error) {
        statusMessage.textContent = error.message;
    } finally {
        simplifyButton.disabled = false;
    }
}

function speakText(text) {
    if (!speechSupported) {
        statusMessage.textContent = "Text-to-speech is not available in this browser.";
        return;
    }

    const trimmed = text.trim();
    if (!trimmed) {
        statusMessage.textContent = "There is no text to read aloud yet.";
        return;
    }

    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(trimmed);
    utterance.rate = currentSpeechRate;
    utterance.pitch = 1;
    utterance.onstart = () => {
        statusMessage.textContent = "Reading aloud now.";
    };
    utterance.onend = () => {
        statusMessage.textContent = "Audio finished.";
    };
    utterance.onerror = () => {
        statusMessage.textContent = "Audio could not be played in this browser.";
    };
    window.speechSynthesis.speak(utterance);
}

function applyReadingControls() {
    document.documentElement.style.setProperty("--reading-size", `${fontSizeControl.value}px`);
    document.documentElement.style.setProperty("--reading-line-height", lineHeightControl.value);
    document.documentElement.style.setProperty("--reading-letter-spacing", `${letterSpacingControl.value}em`);
    document.documentElement.style.setProperty(
        "--reading-font",
        fontFamilyControl.value === "opendyslexic"
            ? '"OpenDyslexic", "Trebuchet MS", sans-serif'
            : '"Lexend", "Trebuchet MS", sans-serif'
    );
    document.body.classList.remove("theme-sun", "theme-mint", "theme-sky");
    document.body.classList.add(`theme-${themeControl.value}`);
}

function applySpeechControls() {
    currentSpeechRate = Number(speechRateControl.value);
    speechRateValue.textContent = `${currentSpeechRate.toFixed(2)}x`;
    updateSpeedButtonStates();
}

function updateSpeedButtonStates() {
    [speedSlowBtn, speedNormalBtn, speedFastBtn].forEach((btn) => btn.classList.remove("active"));
    const rate = Number(speechRateControl.value);
    if (Math.abs(rate - 0.7) < 0.05) {
        speedSlowBtn.classList.add("active");
    } else if (Math.abs(rate - 0.92) < 0.05) {
        speedNormalBtn.classList.add("active");
    } else if (Math.abs(rate - 1.1) < 0.05) {
        speedFastBtn.classList.add("active");
    }
}

simplifyButton.addEventListener("click", analyzeText);
sampleButton.addEventListener("click", () => {
    sourceText.value = sampleText;
    statusMessage.textContent = "Sample text loaded. Select Analyze Text when you're ready.";
});
clearButton.addEventListener("click", () => {
    sourceText.value = "";
    originalResult.className = "reading-surface empty-state";
    simplifiedResult.className = "reading-surface empty-state";
    replacementList.className = "replacement-list empty-state";
    originalResult.textContent = "Your highlighted reading view will appear here.";
    simplifiedResult.textContent = "Your simplified text will appear here.";
    replacementList.textContent = "No word changes yet.";
    statusMessage.textContent = "";
    lastAnalyzedText = "";
    lastSimplifiedText = "";
    if (speechSupported) {
        window.speechSynthesis.cancel();
    }
    applyReadingAssistModes();
});

speakOriginalButton.addEventListener("click", () => {
    speakText(lastAnalyzedText);
});

speakSimplifiedButton.addEventListener("click", () => {
    speakText(lastSimplifiedText);
});

stopSpeechButton.addEventListener("click", () => {
    if (!speechSupported) {
        statusMessage.textContent = "Text-to-speech is not available in this browser.";
        return;
    }
    window.speechSynthesis.cancel();
    statusMessage.textContent = "Audio stopped.";
});

[fontSizeControl, lineHeightControl, letterSpacingControl, themeControl, fontFamilyControl].forEach((control) => {
    control.addEventListener("input", applyReadingControls);
    control.addEventListener("change", applyReadingControls);
});

[speechRateControl].forEach((control) => {
    control.addEventListener("input", applySpeechControls);
    control.addEventListener("change", applySpeechControls);
});

speedSlowBtn.addEventListener("click", () => {
    speechRateControl.value = "0.7";
    applySpeechControls();
});

speedNormalBtn.addEventListener("click", () => {
    speechRateControl.value = "0.92";
    applySpeechControls();
});

speedFastBtn.addEventListener("click", () => {
    speechRateControl.value = "1.1";
    applySpeechControls();
});

[readingRulerControl].forEach((control) => {
    control.addEventListener("input", applyReadingAssistModes);
    control.addEventListener("change", applyReadingAssistModes);
});

document.addEventListener("click", (event) => {
    if (!event.target.closest(".complex-word-wrap")) {
        document.querySelectorAll(".complex-word-wrap.is-open").forEach((node) => {
            node.classList.remove("is-open");
        });
    }
});

if (!speechSupported) {
    speakOriginalButton.disabled = true;
    speakSimplifiedButton.disabled = true;
    stopSpeechButton.disabled = true;
    speechRateControl.disabled = true;
    speechRateValue.textContent = "Unavailable";
}

attachReadingRuler(originalResult);
attachReadingRuler(simplifiedResult);
applyReadingControls();
applySpeechControls();
applyReadingAssistModes();
