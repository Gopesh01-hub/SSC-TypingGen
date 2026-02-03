# import json
# import re
# import random
# import nltk
# from collections import Counter

# # Download NLTK data (only runs once)
# try:
#     nltk.data.find('tokenizers/punkt_tab')
# except LookupError:
#     print("Downloading missing NLTK data...")
#     nltk.download('punkt')
#     nltk.download('punkt_tab')  # <--- THIS WAS MISSING
#     nltk.download('stopwords')

# from nltk.corpus import stopwords
# from nltk.tokenize import word_tokenize

# # ==========================================
# # CONFIGURATION
# # ==========================================
# INPUT_FILE = 'data_updated.json'
# OUTPUT_FILE = 'ssc_training_data.jsonl'

# # 1. Define Categories and their Keywords for Auto-Labeling
# TOPIC_KEYWORDS = {
#     "Economic Policy": ["inflation", "rbi", "gst", "repo", "fiscal", "monetary", "bank", "economy", "rupee", "debt", "gdp", "market"],
#     "Judicial Rulings": ["supreme court", "verdict", "bench", "constitution", "judge", "law", "rights", "justice", "tribunal", "hearing", "plea"],
#     "International Diplomacy": ["bilateral", "summit", "g20", "diplomacy", "ties", "foreign", "border", "pact", "treaty", "envoy", "relations"],
#     "Digital Technology": ["ai", "cyber", "digital", "tech", "internet", "data", "privacy", "semiconductor", "online", "crypto", "app"],
#     "Environmental Crisis": ["climate", "pollution", "emission", "cop", "warming", "environment", "air", "green", "carbon", "monsoon", "ecology"],
#     "Social Reforms": ["education", "school", "gender", "caste", "women", "social", "society", "university", "nep", "literacy", "equality"],
#     "Agriculture": ["farmers", "msp", "crops", "agriculture", "monsoon", "rain", "foodgrains", "wheat", "rice", "harvest", "rural"],
#     "Corporate Governance": ["startup", "ipo", "company", "shares", "stock", "corporate", "sebi", "business", "investor", "valuation"],
#     "National Security": ["defense", "army", "military", "terror", "security", "border", "troops", "forces", "navy", "air force"],
#     "Urban Infrastructure": ["city", "urban", "metro", "transport", "housing", "smart city", "road", "infrastructure", "traffic", "pollution"]
# }

# # ==========================================
# # HELPER FUNCTIONS
# # ==========================================

# def get_topic(text):
#     """
#     Scans the text for keywords to assign a topic.
#     Returns 'General Editorial' if no strong match is found.
#     """
#     text_lower = text.lower()
#     scores = {topic: 0 for topic in TOPIC_KEYWORDS}
    
#     for topic, keywords in TOPIC_KEYWORDS.items():
#         for word in keywords:
#             if word in text_lower:
#                 scores[topic] += 1
    
#     # Get the topic with the highest score
#     best_topic = max(scores, key=scores.get)
    
#     # If no keywords matched (score is 0), return default
#     if scores[best_topic] == 0:
#         return "General Editorial"
#     return best_topic

# def extract_keywords(text, num_keywords=4):
#     """
#     Extracts complex/long words to serve as 'Mandatory Keywords'.
#     """
#     stop_words = set(stopwords.words('english'))
#     words = word_tokenize(text.lower())
    
#     # Filter: must be alphabetic, not a stopword, and length > 6 chars (to get complex words)
#     filtered_words = [w for w in words if w.isalnum() and w not in stop_words and len(w) > 6]
    
#     # Get most common unique words to avoid repetition
#     most_common = [item[0] for item in Counter(filtered_words).most_common(num_keywords)]
#     return ", ".join(most_common)

# def format_instruction(topic, keystrokes, keywords, use_keywords_prompt):
#     """
#     Creates the 'Input' string for the AI.
#     Randomly switches between Type A (Topic+Keys) and Type B (Topic+Keys+Words).
#     """
#     if use_keywords_prompt:
#         return f"Topic: {topic}\nTarget Keystrokes: {keystrokes}\nKeywords: {keywords}"
#     else:
#         return f"Topic: {topic}\nTarget Keystrokes: {keystrokes}"

# # ==========================================
# # MAIN EXECUTION
# # ==========================================

# print(f"Loading {INPUT_FILE}...")
# with open(INPUT_FILE, 'r', encoding='utf-8') as f:
#     raw_data = json.load(f)

# formatted_data = []

# print(f"Processing {len(raw_data)} items...")

# for item in raw_data:
#     paragraph = item.get('paragraph', '').strip()
#     keystrokes = item.get('keyStroke', 0)
    
#     if not paragraph or keystrokes == 0:
#         continue

#     # 1. Determine Topic
#     topic = get_topic(paragraph)
    
#     # 2. Extract Keywords
#     keywords = extract_keywords(paragraph)
    
#     # 3. Create Training Entry
#     # We want the AI to learn BOTH prompt types, so we flip a coin (50/50 chance)
#     use_keywords = random.choice([True, False])
    
#     if use_keywords:
#         instruction_text = "Generate a formal SSC-CGL editorial paragraph based on the topic, target keystroke count, and mandatory keywords provided."
#     else:
#         instruction_text = "Generate a formal SSC-CGL editorial paragraph based on the topic and target keystroke count."

#     input_text = format_instruction(topic, keystrokes, keywords, use_keywords)

#     # 4. Build Alpaca Format Dictionary
#     entry = {
#         "instruction": instruction_text,
#         "input": input_text,
#         "output": paragraph
#     }
    
#     formatted_data.append(entry)

# # ==========================================
# # SAVING OUTPUT
# # ==========================================

# print(f"Saving to {OUTPUT_FILE}...")
# with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
#     for entry in formatted_data:
#         json.dump(entry, f)
#         f.write('\n') # Newline for JSONL format

# print("Done! Here is a sample of your training data:")
# print("-" * 50)
# print(json.dumps(formatted_data[0], indent=4))
# print("-" * 50)
# print(f"You can now load '{OUTPUT_FILE}' directly into Unsloth.")




import json
import re
import unicodedata
import random
import nltk
from collections import Counter

# ==========================================
# 1. SETUP & DOWNLOAD MISSING RESOURCES
# ==========================================
def download_nltk_resources():
    """
    Checks for necessary NLTK data and downloads it if missing.
    Fixes the 'punkt_tab' error automatically.
    """
    resources = ['punkt', 'punkt_tab', 'stopwords']
    for res in resources:
        try:
            if res == 'punkt_tab':
                nltk.data.find('tokenizers/punkt_tab')
            else:
                nltk.data.find(f'tokenizers/{res}')
        except LookupError:
            print(f"Downloading missing NLTK resource: {res}...")
            nltk.download(res, quiet=True)

print("Checking NLTK resources...")
download_nltk_resources()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

# ==========================================
# 2. CONFIGURATION
# ==========================================
INPUT_FILE = 'data_updated.json'
OUTPUT_FILE = 'ssc_training_data_final.jsonl'

# Keywords to auto-detect the topic of the paragraph
TOPIC_KEYWORDS = {
    "Economic Policy": ["inflation", "rbi", "gst", "repo", "fiscal", "monetary", "bank", "economy", "rupee", "debt", "gdp", "market", "finance"],
    "Judicial Rulings": ["supreme court", "verdict", "bench", "constitution", "judge", "law", "rights", "justice", "tribunal", "hearing", "plea", "court"],
    "International Diplomacy": ["bilateral", "summit", "g20", "diplomacy", "ties", "foreign", "border", "pact", "treaty", "envoy", "relations", "minister"],
    "Digital Technology": ["ai", "cyber", "digital", "tech", "internet", "data", "privacy", "semiconductor", "online", "crypto", "app", "satellite"],
    "Environmental Crisis": ["climate", "pollution", "emission", "cop", "warming", "environment", "air", "green", "carbon", "monsoon", "ecology", "water"],
    "Social Reforms": ["education", "school", "gender", "caste", "women", "social", "society", "university", "nep", "literacy", "equality", "welfare"],
    "Agriculture": ["farmers", "msp", "crops", "agriculture", "monsoon", "rain", "foodgrains", "wheat", "rice", "harvest", "rural", "irrigation"],
    "Corporate Governance": ["startup", "ipo", "company", "shares", "stock", "corporate", "sebi", "business", "investor", "valuation", "market"],
    "National Security": ["defense", "army", "military", "terror", "security", "border", "troops", "forces", "navy", "air force", "defence"],
    "Urban Infrastructure": ["city", "urban", "metro", "transport", "housing", "smart city", "road", "infrastructure", "traffic", "pollution", "highway"]
}

# ==========================================
# 3. TEXT CLEANING FUNCTIONS
# ==========================================
def clean_text(text):
    """
    Cleans the text for typing tests:
    - Removes invisible chars (\u00ad).
    - Converts difficult symbols (₹ -> Rs.) so users don't need Alt codes.
    - Standardizes quotes and dashes.
    """
    if not text:
        return ""
    
    # 1. Remove specific garbage characters
    text = text.replace('\u00ad', '').replace('\u200b', '').replace('\ufffd', '')

    # 2. Normalize Unicode (Handles é -> e, ñ -> n)
    # This separates accents from letters (e.g., 'é' becomes 'e' + '´')
    text = unicodedata.normalize('NFKD', text)

    # 3. ASPIRANT-FRIENDLY REPLACEMENTS
    # Replace symbols that require complex Alt codes with standard text
    replacements = {
        # Quotes & Dashes
        '‘': "'", '’': "'",  
        '“': '"', '”': '"',  
        '–': '-', '—': '-',  
        '…': '...',
        
        # Currency & Symbols (The User Request Fix)
        '₹': 'Rs.',        
        '€': 'Euro',       
        '£': 'pounds',     
        '¥': 'Yen',        
        '°': ' degrees',   
        '©': '(c)',
        
        # Keep these (easy to type)
        '%': '%',          
        '$': '$',          
        '+': '+',          
        '=': '='           
    }
    
    for k, v in replacements.items():
        text = text.replace(k, v)

    # 4. Filter for Printable Characters
    # We keep: Basic English (A-Z, a-z), Numbers (0-9), Punctuation, and common symbols ($%&).
    # We remove: Emojis, Mathematical Script (\ud835), etc.
    final_chars = []
    for char in text:
        # Keep ASCII printable range (32-126)
        if 32 <= ord(char) <= 126:
            final_chars.append(char)
        # Handle Newlines if you want to keep paragraphs (usually replace with space for typing tests)
        elif char == '\n':
            final_chars.append(' ')
        # Special case: If normalization left a plain letter 'e' from 'é', we keep it via ASCII check.
        # But we skip the combining marks (accents) which are non-spacing.

    # Join and strip extra spaces
    cleaned = "".join(final_chars)
    return re.sub(r'\s+', ' ', cleaned).strip()

# ==========================================
# 4. DATA PROCESSING FUNCTIONS
# ==========================================
def get_topic(text):
    """Assigns one of the 10 topics based on keyword matches."""
    text_lower = text.lower()
    scores = {topic: 0 for topic in TOPIC_KEYWORDS}
    
    for topic, keywords in TOPIC_KEYWORDS.items():
        for word in keywords:
            if word in text_lower:
                scores[topic] += 1
    
    best_topic = max(scores, key=scores.get)
    if scores[best_topic] == 0:
        return "General Editorial"
    return best_topic

def extract_keywords(text, num=4):
    """Extracts 4 difficult/long words to use as prompt constraints."""
    stop_words = set(stopwords.words('english'))
    # Tokenize (now safe with punkt_tab)
    words = word_tokenize(text.lower())
    
    # Filter: alphabetic, not stopword, len > 6
    filtered = [w for w in words if w.isalnum() and w not in stop_words and len(w) > 6]
    
    # Get most frequent
    most_common = [item[0] for item in Counter(filtered).most_common(num)]
    return ", ".join(most_common)

def format_prompt(topic, keystrokes, keywords, use_keywords_prompt):
    """Creates the exact input string the AI will see."""
    if use_keywords_prompt:
        return f"Topic: {topic}\nTarget Keystrokes: {keystrokes}\nKeywords: {keywords}"
    else:
        return f"Topic: {topic}\nTarget Keystrokes: {keystrokes}"

# ==========================================
# 5. MAIN EXECUTION LOOP
# ==========================================
print("-" * 40)
print(f"Reading {INPUT_FILE}...")

try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
except FileNotFoundError:
    print(f"ERROR: File '{INPUT_FILE}' not found. Please place it in this folder.")
    exit()

formatted_data = []
print(f"Processing {len(raw_data)} items...")

for i, item in enumerate(raw_data):
    # 1. Get raw text
    raw_p = item.get('paragraph', '')
    
    # 2. Clean it (Removes emojis, fixes Rs., etc.)
    clean_p = clean_text(raw_p)
    
    # Skip empty or too short paragraphs
    if len(clean_p) < 50:
        continue

    # 3. Calculate metrics on the NEW clean text
    real_keystrokes = len(clean_p)
    topic = get_topic(clean_p)
    keywords = extract_keywords(clean_p)
    
    # 4. Randomly assign prompt type (50% simple, 50% keyword-constrained)
    use_keywords = random.choice([True, False])
    
    if use_keywords:
        instruction = "Generate a formal SSC-CGL editorial paragraph based on the topic, target keystroke count, and mandatory keywords provided."
    else:
        instruction = "Generate a formal SSC-CGL editorial paragraph based on the topic and target keystroke count."

    input_text = format_prompt(topic, real_keystrokes, keywords, use_keywords)

    # 5. Build the Alpaca-style entry
    entry = {
        "instruction": instruction,
        "input": input_text,
        "output": clean_p
    }
    
    formatted_data.append(entry)

# ==========================================
# 6. SAVE OUTPUT
# ==========================================
print(f"Saving {len(formatted_data)} training samples to {OUTPUT_FILE}...")

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    for entry in formatted_data:
        json.dump(entry, f)
        f.write('\n')

print("-" * 40)
print("SUCCESS!")
print(f"File created: {OUTPUT_FILE}")
print("You can now upload this file to Colab/Unsloth for fine-tuning.")
print("-" * 40)



