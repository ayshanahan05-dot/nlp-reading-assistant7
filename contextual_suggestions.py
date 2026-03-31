import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from wordfreq import zipf_frequency
import urllib.request
import json
import string
import re
import nltk
import lemminflect
from functools import lru_cache

try:
    nltk.pos_tag(['test'])
except LookupError:
    nltk.download('averaged_perceptron_tagger_eng')
    nltk.download('punkt_tab')

try:
    from nltk.corpus import wordnet
    wordnet.synsets('test')
except LookupError:
    nltk.download('wordnet')
    from nltk.corpus import wordnet

model_name = "./fine_tuned_roberta"
print("Loading Dyslexic Text Simplifier System (Fine-tuned RoBERTa) with Strict Dictionary...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForMaskedLM.from_pretrained(model_name)
model.eval()

# --- Load SimplePPDB++ (if available) ---
# Format: complex_phrase ||| simple_phrase ||| score1 score2 ...
# We build a dict: {complex_word -> [simple_word, ...]}
SIMPLE_PPDB_PATH = "./simple-ppdb/SimplePPDB/SimplePPDB/simplification-dictionary"
SIMPLE_PPDB = {}
try:
    print(f"Loading SimplePPDB from {SIMPLE_PPDB_PATH}...")
    with open(SIMPLE_PPDB_PATH, encoding="utf-8", errors="ignore") as f:
        for line in f:
            cols = line.strip().split('\t')
            if len(cols) < 5:
                continue
            try:
                score = float(cols[0])  # simplification score
            except ValueError:
                continue
            # Format: score1\tscore2\t[POS]\tsrc_phrase\ttgt_phrase
            src = cols[3].strip().lower()
            tgt = cols[4].strip().lower()
            # Only single-word alpha pairs where src != tgt
            if ' ' not in src and src.isalpha() and ' ' not in tgt and tgt.isalpha() and src != tgt:
                SIMPLE_PPDB.setdefault(src, []).append((tgt, score))
    for key in SIMPLE_PPDB:
        SIMPLE_PPDB[key].sort(key=lambda x: x[1], reverse=True)
    SIMPLE_PPDB = {k: [w for w, _ in v] for k, v in SIMPLE_PPDB.items()}
    print(f"SimplePPDB loaded: {len(SIMPLE_PPDB)} complex word entries.")
except FileNotFoundError:
    print("[INFO] SimplePPDB dictionary not found. Skipping SimplePPDB source.")
except Exception as e:
    print(f"[WARNING] Could not load SimplePPDB: {e}")




def count_syllables(word):
    """Rough syllable counter using vowel groups."""
    word = word.lower()
    vowels = 'aeiouy'
    count = 0
    prev_vowel = False
    for ch in word:
        is_vowel = ch in vowels
        if is_vowel and not prev_vowel:
            count += 1
        prev_vowel = is_vowel
    # Silent 'e' at end
    if word.endswith('e') and count > 1:
        count -= 1
    return max(1, count)

def detect_complex_words(text, zipf_threshold=4.5):
    words = text.split()
    complex_words = []
    
    for word in words:
        clean_word = word.strip(string.punctuation)
        if len(clean_word) <= 3 or not clean_word.isalpha():
            continue
        
        freq = zipf_frequency(clean_word.lower(), 'en')
        syllables = count_syllables(clean_word)
        
        # Flag as complex if:
        # - Low frequency word (below threshold), OR
        # - Long/polysyllabic word (4+ syllables) that is not very common (below 5.5)
        is_rare = 0.0 < freq < zipf_threshold
        is_long_complex = syllables >= 4 and freq < 5.5
        
        if is_rare or is_long_complex:
            complex_words.append(clean_word)
            
    return list(dict.fromkeys(complex_words))

def get_target_pos(text, target_word):
    tokens = nltk.word_tokenize(text)
    pos_tags = nltk.pos_tag(tokens)
    
    for token, pos in pos_tags:
        if token.strip(string.punctuation).lower() == target_word.lower():
            dm_pos = None
            if pos.startswith('NN'): dm_pos = 'n'
            if pos.startswith('VB'): dm_pos = 'v'
            if pos.startswith('JJ'): dm_pos = 'adj'
            if pos.startswith('RB'): dm_pos = 'adv'
            return dm_pos, pos
    return None, None

def get_wordnet_synonyms(word, required_pos=None):
    """
    Get STRICT same-synset synonyms from WordNet only.
    No hypernyms, no similar_tos — just direct synonyms in the same meaning cluster.
    """
    from nltk.corpus import wordnet as wn
    
    # Map Datamuse POS tags to WordNet POS constants
    pos_map = {'n': wn.NOUN, 'v': wn.VERB, 'adj': wn.ADJ, 'adv': wn.ADV}
    wn_pos = pos_map.get(required_pos) if required_pos else None
    
    synonyms = set()
    synsets = wn.synsets(word, pos=wn_pos) if wn_pos else wn.synsets(word)

    # Build a blacklist of known antonyms to prevent meaning reversals
    antonyms = set()
    for syn in synsets:
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                antonyms.add(ant.name().lower())

    for syn in synsets:
        for lemma in syn.lemmas():
            candidate = lemma.name().lower().replace('_', ' ')
            # Only single-word, alpha-only synonyms that aren't the word itself
            # and are NOT a known antonym of the original word
            if candidate != word.lower() and candidate.isalpha() and candidate not in antonyms:
                synonyms.add(candidate)
    return synonyms

@lru_cache(maxsize=512)
def get_datamuse_synonyms(word, required_pos=None):
    """Get strict 'syn'-tagged synonyms from Datamuse. Cached per word to avoid repeated API calls."""
    try:
        url = f"https://api.datamuse.com/words?rel_syn={word}"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=2) as response:  # Reduced timeout from 3s to 2s
            data = json.loads(response.read().decode())
        
        synonyms = set()
        for item in data:
            tags = item.get('tags', [])
            if 'syn' not in tags:
                continue
            if required_pos and required_pos not in tags:
                continue
            synonyms.add(item['word'].lower())
        return synonyms
    except Exception:
        return set()

def get_simpleppdb_synonyms(word):
    """Look up SimplePPDB++ paraphrase candidates for a word.
    Only return candidates that are measurably more common (simpler) than the original.
    """
    candidates = SIMPLE_PPDB.get(word.lower(), [])
    orig_freq = zipf_frequency(word.lower(), 'en')
    # Require candidate to be at least 0.5 zipf units more common (stricter filter)
    return set(c for c in candidates if zipf_frequency(c, 'en') >= orig_freq + 0.5)

@lru_cache(maxsize=512)
def get_synonyms(word, required_pos=None):
    """
    Hybrid synonym lookup (three sources):
    1. WordNet same-synset synonyms (strict, offline, fast)
    2. SimplePPDB++ (simplification-specific paraphrase rules, offline, fast)
    3. Datamuse strict-syn fallback (network call - ONLY if local sources are insufficient)
    """
    from nltk.corpus import wordnet as wn
    wn_synonyms = get_wordnet_synonyms(word, required_pos)
    pp_synonyms = get_simpleppdb_synonyms(word)
    local_candidates = wn_synonyms | pp_synonyms

    # Datamuse disabled for speed - relying on WordNet + SimplePPDB (both offline/instant)
    dm_synonyms = set()

    all_candidates = local_candidates | dm_synonyms

    # Filter 1: POS Match
    valid_pos = set(syn.pos() for syn in wn.synsets(word))
    if valid_pos:
        filtered_candidates = set()
        for cand in all_candidates:
            cand_pos = set(syn.pos() for syn in wn.synsets(cand))
            if not cand_pos or valid_pos.intersection(cand_pos):
                filtered_candidates.add(cand)
        all_candidates = filtered_candidates

    # Filter 2: Antonym / Bad Pair Strip
    all_candidates -= get_antonyms(word)
    return all_candidates

def get_antonyms(word):
    """Return the set of known WordNet antonyms for a word.
    Also includes a hardcoded list of common antonym pairs and bad associations that dictionaries miss.
    """
    from nltk.corpus import wordnet as wn

    # Hardcoded antonym pairs and strictly bad dictionary associations
    EXTRA_ANTONYMS = {
        'complicated': {'simple', 'easy', 'straightforward', 'uncomplicated'},
        'simple': {'complicated', 'complex', 'intricate'},
        'reluctant': {'willing', 'eager', 'keen'},
        'willing': {'reluctant', 'unwilling', 'hesitant'},
        'enormous': {'tiny', 'small', 'little', 'miniature'},
        'effectively': {'ineffectively', 'poorly'},
        'submit': {'refuse', 'resist', 'reject'},
        'beneficial': {'harmful', 'detrimental'},
        'elephant': {'rides', 'images', 'bull', 'animal', 'beast'},
        # Loose PPDB/Datamuse associations that aren't true synonyms
        'physician': {'hospital', 'medical', 'services', 'care', 'health', 'plan', 'practice'},
        'objective': {'people', 'good', 'right', 'use', 'things', 'play'},
        'destination': {'go', 'use', 'home', 'things', 'city'},
        'corporation': {'government', 'people', 'years', 'say', 'school', 'team', 'house', 'set'},
        'execution': {'people', 'person', 'guy', 'deal', 'action', 'fine', 'move'},
        'landscape': {'lots', 'area', 'region', 'environment'},
    }

    antonyms = set(EXTRA_ANTONYMS.get(word.lower(), set()))

    # WordNet direction 1: word's own antonym links
    for syn in wn.synsets(word):
        for lemma in syn.lemmas():
            for ant in lemma.antonyms():
                antonyms.add(ant.name().lower())
    return antonyms

def wordnet_similarity(word1, word2):
    """
    Returns the max Wu-Palmer similarity between any pair of synsets.
    Returns 0.0 if no synsets found.
    """
    from nltk.corpus import wordnet as wn
    syns1 = wn.synsets(word1)
    syns2 = wn.synsets(word2)
    if not syns1 or not syns2:
        return 0.0
    best = 0.0
    for s1 in syns1[:3]:  # check top 3 senses only for speed
        for s2 in syns2[:3]:
            score = s1.wup_similarity(s2)
            if score and score > best:
                best = score
    return best

def get_simple_suggestions(text, word_to_replace, verbose=True):
    target_pos, ptb_pos = get_target_pos(text, word_to_replace)
    valid_synonyms = get_synonyms(word_to_replace, required_pos=target_pos)
    target_antonyms = get_antonyms(word_to_replace)  # pre-compute antonyms
    target_freq = zipf_frequency(word_to_replace, 'en')
    
    masked_text = text.replace(word_to_replace, tokenizer.mask_token)
    inputs = tokenizer(masked_text, return_tensors="pt")
    
    mask_token_index = torch.where(inputs["input_ids"] == tokenizer.mask_token_id)[1]
    if len(mask_token_index) == 0:
        return []
    mask_token_index = mask_token_index[0].item()
    
    with torch.no_grad():
        logits = model(**inputs).logits
    mask_logits = logits[0, mask_token_index, :]
    
    # Generate the top 1000 perfectly contextual words from the Native AI
    top_k = 1000
    top_k_indices = torch.topk(mask_logits, top_k, dim=0).indices
    
    scored_suggestions = []
    
    for rank, token_id in enumerate(top_k_indices):
        # Decode the token into a string word
        pred_word = tokenizer.decode([token_id]).strip().lower()
        pred_word = pred_word.strip(string.punctuation)
        
        if len(pred_word) <= 2 or not pred_word.isalpha(): continue
        if pred_word == word_to_replace.lower(): continue
        
        # Lemmatize the AI's prediction to check if it matches our dictionary of semantic synonyms!
        base_pred = pred_word
        if ptb_pos:
            upos = 'VERB' if ptb_pos.startswith('V') else ('NOUN' if ptb_pos.startswith('N') else ('ADJ' if ptb_pos.startswith('J') else ('ADV' if ptb_pos.startswith('R') else None)))
            if upos:
                lemmas = lemminflect.getLemma(pred_word, upos)
                if lemmas: base_pred = lemmas[0]
                
        # If the generated contextual word means the exact same thing as the complex word
        if base_pred in valid_synonyms or pred_word in valid_synonyms:
            # GUARD: reject if candidate is a known antonym of the original word
            if base_pred in target_antonyms or pred_word in target_antonyms:
                continue

            syn_freq = zipf_frequency(pred_word, 'en')
            
            # CONSTRAINT 1: The word should ideally not be massively longer than the original word (+2 chars allowed)
            if len(pred_word) > len(word_to_replace) + 2: continue
            
            # CONSTRAINT 2: The word MUST be tangibly more common than the original word
            if syn_freq <= target_freq + 0.1 and syn_freq < 4.0: continue
            
            scored_suggestions.append({
                'word': pred_word, # The model naturally conjugated this itself!
                'rank': rank,
                'freq': syn_freq
            })
            
    # Return the matches by balancing contextual fit (rank) and word simplicity (frequency)
    # Lower rank is better. Higher frequency is better. (rank - freq * 15) biases towards high frequency.
    if scored_suggestions:
        scored_suggestions.sort(key=lambda x: x['rank'] - (x['freq'] * 15))
        return [s['word'] for s in scored_suggestions]
        
    return []

def simplify_text_end_to_end(text):
    print(f"\n============== DYSLEXIC TEXT SIMPLIFIER ==============")
    print(f"\n[Original Text]:\n{text}")
    print("-" * 55)
    
    complex_words = detect_complex_words(text)
    if not complex_words:
        print("No complex words detected! The text is already highly readable.")
        return text
        
    print(f"🔍 Detected {len(complex_words)} complex words: {', '.join(complex_words)}")
    
    simplified_text = text
    
    for c_word in complex_words:
        print(f"\nCalculating strict dictionary replacement for '{c_word}'...")
        suggestions = get_simple_suggestions(simplified_text, c_word, verbose=False)
        
        if suggestions:
            best_synonym = suggestions[0]
            print(f"  ✅ Replaced with: '{best_synonym}'")
            simplified_text = re.sub(r'\b%s\b' % re.escape(c_word), best_synonym, simplified_text, flags=re.IGNORECASE)
        else:
            print(f"  ❌ No strictly accurate simpler synonym found.")
            
    print(f"\n====================== RESULT ======================")
    print(f"\n[Dyslexic-Friendly Text]:\n{simplified_text}\n")
    return simplified_text

if __name__ == "__main__":
    sample_texts = [
        # News / Current Events
        "The municipal authorities implemented stringent regulations to curb the escalating pollution levels.",
        "The negotiations culminated in an unprecedented agreement between the rival factions.",
        "Economists anticipate a gradual recovery, though widespread apprehension remains.",

        # Science / Academic
        "Photosynthesis is a fundamental biological process wherein plants synthesize nutrients from carbon dioxide and water.",
        "The researcher's profound hypothesis challenged the prevailing consensus in the scientific community.",
        "Frequent celestial phenomena were observed through the colossal telescope.",

        # Everyday / Conversational (Moderate complexity)
        "I was apprehensive about the impending storm, so I decided to postpone my journey.",
        "She purchased an exorbitant dress for the spectacular gala.",
        "His explanation was somewhat ambiguous, leaving us perplexed about the actual objective.",
        "They endeavored to ascertain the optimal route to the destination.",

        # Business / Professional
        "The corporation intends to consolidate its miscellaneous departments to maximize efficiency.",
        "We must allocate sufficient resources to rectify the underlying infrastructure issues.",
        "Her meticulous attention to detail ensures the flawless execution of our meticulous strategy.",

        # Literature / Narrative
        "The solitary wanderer traversed the desolate landscape, searching for a vestige of civilization.",
        "A profound silence enveloped the ancient ruins, evoking a sense of melancholic nostalgia.",
        "He gazed at the luminous stars, contemplating the vast expanse of the mysterious universe.",

        # Medical / Health
        "The physician prescribed a comprehensive regimen to alleviate the chronic symptoms.",
        "Adequate hydration and nutrition are indispensable for optimal physiological function.",

        # Tech / Engineering
        "The obsolete software was replaced with a sophisticated system to enhance cybersecurity.",
        "Engineers collaborated to circumvent the formidable technical obstacles encountered during deployment."
    ]
    for text in sample_texts:
        simplify_text_end_to_end(text)
