# ============================================================
# Run this in Google Colab to build a SimplePPDB-style lookup
# from ASSET + TSAR (available on HuggingFace, always accessible)
#
# Once it finishes, download 'simple_ppdb.txt' from the left panel
# and place it in: c:\Users\hp\Downloads\deberta\simple_ppdb.txt
# ============================================================

!pip install datasets -q

from datasets import load_dataset
from wordfreq import zipf_frequency

pairs = {}  # {complex -> [(simple, score), ...]}

# ---- SOURCE 1: ASSET ----
# ASSET has 10 human simplifications per sentence.
# We align original words vs. simplified words to extract pairs.
print("Loading ASSET...")
for split in ["validation", "test"]:
    ds = load_dataset("asset", split=split)
    for item in ds:
        orig_words = set(item["original"].lower().split())
        for simp in item["simplifications"]:
            simp_words = set(simp.lower().split())
            removed = orig_words - simp_words   # words that were replaced/removed
            added   = simp_words - orig_words   # simpler words that were added
            for cw in removed:
                if not cw.isalpha() or len(cw) < 4: continue
                cw_freq = zipf_frequency(cw, 'en')
                for sw in added:
                    if not sw.isalpha() or len(sw) < 2 or sw == cw: continue
                    sw_freq = zipf_frequency(sw, 'en')
                    score = sw_freq - cw_freq
                    if score > 0:  # sw is simpler (higher freq)
                        pairs.setdefault(cw, []).append((sw, score))
print(f"  -> {len(pairs)} entries after ASSET")

# ---- SOURCE 2: TSAR 2022 ----
print("Loading TSAR 2022...")
try:
    tsar = load_dataset("TSAR-2022-Shared-Task-EN", split="train")
except:
    try:
        tsar = load_dataset("tsar_lexical_simplification", "en", split="train")
    except:
        tsar = None
        print("  -> TSAR not found, skipping")

if tsar:
    for item in tsar:
        cw = item.get("complex_word", "").strip().lower()
        subs = item.get("substitutes", item.get("simplifications", []))
        if isinstance(subs, str):
            subs = subs.split()
        cw_freq = zipf_frequency(cw, 'en')
        for sw in subs:
            sw = sw.strip().lower()
            if not sw.isalpha() or sw == cw: continue
            sw_freq = zipf_frequency(sw, 'en')
            score = sw_freq - cw_freq
            if score > 0:
                pairs.setdefault(cw, []).append((sw, score))
    print(f"  -> {len(pairs)} entries after TSAR")

# ---- WRITE OUTPUT ----
print("Writing simple_ppdb.txt...")
with open("simple_ppdb.txt", "w", encoding="utf-8") as f:
    for cw, subs in pairs.items():
        seen = set()
        for sw, score in sorted(subs, key=lambda x: x[1], reverse=True):
            if sw not in seen:
                f.write(f"{cw}\t{sw}\t{score:.4f}\t1.0\n")
                seen.add(sw)

print(f"Done! {len(pairs)} complex word entries written to simple_ppdb.txt")
print("Download it from the Colab file panel on the left.")
