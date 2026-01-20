# SECTION 1: SETUP & DEPENDENCIES

import torch
import json
import re
import requests
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from torch import nn
import sys

# Check for GPU
if torch.cuda.is_available():
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
    device = torch.device("cuda")
else:
    print("⚠️ No GPU detected. Inference will use CPU.")
    device = torch.device("cpu")

# SECTION 2: DATASET DOWNLOAD (for refitting TF-IDF vectorizer on original data)

print("📥 Downloading HateXplain dataset for vectorizer fitting...")

local_data_dir = Path("/home/tudor.lepadatu/Avalanche/data")
dataset_file = local_data_dir / "hatexplain_dataset.json"

if not dataset_file.exists():
    raw_urls = [
        "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json",
        "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json",
    ]
    for url in raw_urls:
        try:
            r = requests.get(url, timeout=20)
            if r.status_code == 200:
                with open(dataset_file, "wb") as f:
                    f.write(r.content)
                print(f"✅ Downloaded to {dataset_file}")
                break
        except Exception as e:
            print(f"❌ Failed: {e}")
    if not dataset_file.exists():
        raise FileNotFoundError("Could not download dataset. Please download manually.")

# SECTION 3: DATA PARSING FOR VECTORIZER

print("🔧 Parsing data for TF-IDF fitting...")

def safe_parse(x):
    if x is None or (isinstance(x, str) and x.strip() in ["", "nan"]):
        return None
    if isinstance(x, (list, dict)):
        return x
    try:
        return json.loads(x) if isinstance(x, str) else x
    except:
        return x

def reconstruct_text(tokens):
    if not tokens or isinstance(tokens, str):
        return ""
    clean_tokens = [t for t in tokens if isinstance(t, str) and t.lower() not in ["<user>", "<url>"]]
    return " ".join(clean_tokens)

with open(dataset_file, "r", encoding="utf-8") as f:
    data = json.load(f)
records = list(data.values()) if isinstance(data, dict) else data
df = pd.json_normalize(records)

df['post_tokens_parsed'] = df['post_tokens'].apply(safe_parse)
df['text'] = df['post_tokens_parsed'].apply(reconstruct_text)

print(f"Loaded {len(df)} records for vectorizer fitting.")

# SECTION 4: FIT TF-IDF VECTORIZER (using same params as original)

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', max_df=0.95, min_df=2)
vectorizer.fit(df['text'])
print("✅ TF-IDF Vectorizer fitted on original dataset.")

# SECTION 5: MLP MODEL DEFINITION (same as original)

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size=512, num_classes=3):
        super(MLP, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(0.7)
        self.layer2 = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.layer2(x)
        return x

# Load the model
input_size = 5000  # Matches max_features
model = MLP(input_size).to(device)
model_path = "/home/tudor.lepadatu/Avalanche/models/mlp_final_model.pth"

# Fix for DataParallel state_dict
state_dict = torch.load(model_path, map_location=device)
if all(key.startswith('module.') for key in state_dict.keys()):
    # Strip 'module.' prefix from state_dict keys
    state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
model.load_state_dict(state_dict)
model.eval()
print(f"✅ Model loaded from {model_path}")

# SECTION 6: HELPER FUNCTIONS (from original code)

VIOLENCE_WORDS = {"kill", "murder", "die", "exterminate", "destroy", "rape"}
SLUR_INDICATORS = {"nigger", "fag", "kike"}

def compute_severity(text, label_id):
    text_lower = str(text).lower()
    severity = {0: 0, 1: 1, 2: 2}.get(label_id, 0)
    if any(w in text_lower for w in VIOLENCE_WORDS):
        severity = max(severity, 2)
    if any(w in text_lower for w in SLUR_INDICATORS):
        severity = max(severity, 1)
    if re.search(r"[A-Z]{4,}", text) or text.count("!") >= 3:
        severity = min(2, severity + 1)
    severity_map = {0: "low", 1: "medium", 2: "high"}
    return severity_map[severity]

def get_important_tokens(text, top_k=3):
    tokens = text.split()
    scored = [(t, len(t) + (5 if t[0].isupper() else 0)) for t in tokens if len(t) > 3]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [t[0] for t in scored[:top_k]]

label_map = {0: "normal", 1: "offensive", 2: "hate"}

# SECTION 7: INFERENCE FUNCTION

def infer_hate_speech(text):
    # Vectorize the text
    X = vectorizer.transform([text]).toarray()
    X_tensor = torch.FloatTensor(X).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs.data, 1)
        label_id = predicted.item()
    
    label = label_map[label_id]
    is_hate = label == "hate"
    severity_score = compute_severity(text, label_id)
    explanation = get_important_tokens(text)
    
    result = {
        "text": text,
        "is_hate": is_hate,
        "label": label,
        "severity_score": severity_score,
        "explanation": explanation
    }
    return result

# SECTION 8: MAIN EXECUTION

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python infer_speech.py \"Your text here\"")
        print("Example: python infer_speech.py \"Send them back to where they came from!\"")
        sys.exit(1)
    
    input_text = sys.argv[1]
    result = infer_hate_speech(input_text)
    print(json.dumps(result, indent=2))
