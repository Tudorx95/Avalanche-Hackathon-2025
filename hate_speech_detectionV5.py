# SECTION 1: SETUP & DEPENDENCIES

# First interogate available GPUs 
import torch
if torch.cuda.is_available():
    print(f"✅ GPU detected: {torch.cuda.get_device_name(0)}")
    print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    device = torch.device("cuda")
else:
    print("⚠️ WARNING: No GPU detected! Training will be slow.")
    device = torch.device("cpu")
    print("   Switch to GPU runtime if available.\n")

# Next continue to import necessarily libraries 
import json, re, requests, random
from pathlib import Path
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import nltk                             # natural language Toolkit used in NLP for text preprocessing (syntactic and semantic analysis)
nltk.download('stopwords', quiet=True)  # downloads a set of predefined words in common language 
nltk.download('wordnet', quiet=True)    # WordNet database for synonyms
nltk.download('averaged_perceptron_tagger', quiet=True)  # POS tagger
from nltk.corpus import wordnet
import nlpaug.augmenter.word as naw     # used for data augumentation; generates new data for training 
from transformers import MarianTokenizer, MarianMTModel  # from HuggingFace for automating translation 
                        # MarianTokenizer -> converts text in numeric tokens for model
                        # MarianMTModel -> ML translation model (en<->fr)

from sklearn.model_selection import train_test_split     # for splitting dataset
from sklearn.metrics import classification_report, confusion_matrix  # for metrics; precision, recall, f1_score; 
                                                                     # confusion matrix for classifying how many are correct
from torch import nn, optim     # for defining neural networks
from torch.utils.data import DataLoader, TensorDataset  # for data manipulation using Pytorch 
from torch.nn import DataParallel       # for training a model on multiple GPUs 

print("✅ Dependencies installed\n")

# SECTION 2: DATASET DOWNLOAD

print("📥 Downloading HateXplain dataset...")

local_data_dir = Path("/home/tudor.lepadatu/Avalanche/data")
local_data_dir.mkdir(parents=True, exist_ok=True)
dataset_file = local_data_dir / "hatexplain_dataset.json"

raw_urls = [
    "https://raw.githubusercontent.com/punyajoy/HateXplain/master/Data/dataset.json",
    "https://raw.githubusercontent.com/hate-alert/HateXplain/master/Data/dataset.json",
]

for url in raw_urls:
    try:
        print(f"Trying: {url}")
        r = requests.get(url, timeout=20)
        if r.status_code == 200 and len(r.content) > 1000:
            with open(dataset_file, "wb") as f:
                f.write(r.content)
            print(f"✅ Downloaded to {dataset_file}\n")
            break
    except Exception as e:
        print(f"❌ Failed: {e}")

if not dataset_file.exists():
    raise FileNotFoundError("Could not download HateXplain. Check URLs or upload manually.")


# SECTION 3: DATA PARSING & PREPROCESSING

print("🔧 Parsing and preprocessing data...")

def safe_parse(x):
    # returns the json object 
    if x is None or (isinstance(x, str) and x.strip() in ["", "nan"]):
        return None
    if isinstance(x, (list, dict)):
        return x
    try:
        return json.loads(x) if isinstance(x, str) else x
    except:
        try:
            return ast.literal_eval(x)
        except:
            return x

def reconstruct_text(tokens):
    if not tokens or isinstance(tokens, str):
        return ""
    # Clean tokens of names and urls. 
    clean_tokens = [t for t in tokens if isinstance(t, str) and t.lower() not in ["<user>", "<url>"]]
    return " ".join(clean_tokens)

def get_majority_label(annotators):
    ann = safe_parse(annotators)
    if not ann:
        return "normal"
    labels = [a.get("label", "").lower() for a in ann if isinstance(a, dict)]
    if not labels:
        return "normal"
    label_map = {"hatespeech": "hate", "hate_speech": "hate", "hateful": "hate",
                 "offensive": "offensive", "abusive": "offensive",
                 "normal": "normal", "no-hate": "normal"}
    normalized = [label_map.get(l.strip(), l.strip()) for l in labels]
    return Counter(normalized).most_common(1)[0][0]

def aggregate_rationales(rationales, token_count):
    rat = safe_parse(rationales)
    if not rat or token_count == 0:
        return [0] * token_count, ""
    masks = [r[:token_count] if len(r) >= token_count else r + [0] * (token_count - len(r))
             for r in rat if isinstance(r, list) and all(isinstance(x, int) for x in r)]
    if not masks:
        return [0] * token_count, ""
    arr = np.array(masks)
    majority_mask = (arr.sum(axis=0) >= len(masks) / 2).astype(int).tolist()
    return majority_mask, ""

# Load JSON files
with open(dataset_file, "r", encoding="utf-8") as f:
    data = json.load(f)
records = list(data.values()) if isinstance(data, dict) else data
df = pd.json_normalize(records)     # normalize data into Pandas DataFrame; basically transforming into a table of data
print(f"Loaded {len(df)} records")

# Parse columns as lists using safe_parse func 
for col in ['annotators', 'rationales', 'post_tokens']:
    if col in df.columns:
        df[f'{col}_parsed'] = df[col].apply(safe_parse)

# Reconstruct text -> creates a readable text string from the tokenized object from the table 
df['text'] = df['post_tokens_parsed'].apply(reconstruct_text)

# Extract labels -> single label derived for each sample based on the majority vote of annotators 
# converts it to a numerical ID for model training
df['label'] = df['annotators_parsed'].apply(get_majority_label)
df['label_id'] = df['label'].map({"normal": 0, "offensive": 1, "hate": 2})

# Get rationales -> aggregates rationale data; token scores from annotators to binary mask.  
rationale_data = df.apply(lambda row: aggregate_rationales(
    row.get('rationales_parsed'), len(row.get('post_tokens_parsed', []))), axis=1)
df['rationale_mask'] = [r[0] for r in rationale_data]

print("\n📊 Label Distribution:")
print(df['label'].value_counts())

# SECTION 4: SEVERITY SCORING

print("\n🔥 Computing severity scores...")

VIOLENCE_WORDS = {"kill", "murder", "die", "exterminate", "destroy", "rape"}
SLUR_INDICATORS = {"nigger", "fag", "kike"}

def compute_severity(row):
    text = str(row['text']).lower()
    severity = {0: 0, 1: 1, 2: 2}.get(row['label_id'], 0)
    if any(w in text for w in VIOLENCE_WORDS):
        severity = max(severity, 2)
    if any(w in text for w in SLUR_INDICATORS):
        severity = max(severity, 1)
    if re.search(r"[A-Z]{4,}", row['text']) or row['text'].count("!") >= 3:
        severity = min(2, severity + 1)
    return severity

df['severity'] = df.apply(compute_severity, axis=1)

# SECTION 5: EXPLORATORY DATA ANALYSIS (EDA)

print("\n📈 Performing Exploratory Data Analysis (EDA)...")

# Label Distribution
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='label', order=['normal', 'offensive', 'hate'])
plt.title("Label Distribution")
plt.xlabel("Label")
plt.ylabel("Count")
plt.show()

# Text Length Analysis
df['text_length'] = df['text'].str.len()
plt.figure(figsize=(8, 6))
sns.histplot(data=df, x='text_length', bins=50)
plt.title("Distribution of Text Lengths")
plt.xlabel("Text Length (characters)")
plt.ylabel("Count")
plt.show()

# Severity Distribution
plt.figure(figsize=(8, 6))
sns.countplot(data=df, x='severity', order=[0, 1, 2])
plt.title("Severity Score Distribution")
plt.xlabel("Severity (0=Low, 1=Medium, 2=High)")
plt.ylabel("Count")
plt.show()

print("✅ EDA complete")

# SECTION 6: EASY DATA AUGMENTATION (EDA)

print("\n🔄 Applying Easy Data Augmentation (EDA)...")

def get_synonyms(word):
    """Get synonyms for a word using WordNet database"""
    synonyms = set()
    for syn in wordnet.synsets(word):
        for lemma in syn.lemmas():
            synonym = lemma.name().replace('_', ' ')
            if synonym.lower() != word.lower():
                synonyms.add(synonym)
    return list(synonyms)

def synonym_replacement(text, n=2):
    """Replace n words with their synonyms in the input to create similar text"""
    words = text.split()
    random_word_list = list(set([word for word in words if word.isalnum()]))
    random.shuffle(random_word_list)
    
    num_replaced = 0
    for random_word in random_word_list:
        synonyms = get_synonyms(random_word)
        if len(synonyms) > 0:
            synonym = random.choice(synonyms)
            words = [synonym if word == random_word else word for word in words]
            num_replaced += 1
        if num_replaced >= n:
            break
    
    return ' '.join(words)

""" Functions to insert n randomly choosen words (random_insertion) in different parts of text."""
def random_insertion(text, n=1):
    """Randomly insert n synonyms into the text"""
    words = text.split()
    for _ in range(n):
        add_word(words)
    return ' '.join(words)

def add_word(words):
    """Helper function for random insertion"""
    synonyms = []
    counter = 0
    while len(synonyms) < 1:    # try to find a synonim for the word in the words list
        if len(words) == 0:
            return
        random_word = words[random.randint(0, len(words)-1)]
        synonyms = get_synonyms(random_word)
        counter += 1
        if counter >= 10:
            return
    
    random_synonym = random.choice(synonyms)
    random_idx = random.randint(0, len(words)-1)
    words.insert(random_idx, random_synonym)

def random_swap(text, n=1):
    """Randomly swap n pairs of words"""
    words = text.split()
    for _ in range(n):
        if len(words) < 2:
            return text
        idx1, idx2 = random.sample(range(len(words)), 2)
        words[idx1], words[idx2] = words[idx2], words[idx1]
    return ' '.join(words)

def random_deletion(text, p=0.1):
    """Randomly delete words with probability p"""
    words = text.split()
    if len(words) == 1:
        return text
    
    new_words = []
    for word in words:
        if random.uniform(0, 1) > p:
            new_words.append(word)
    
    if len(new_words) == 0:
        return random.choice(words)
    
    return ' '.join(new_words)

def eda(text, alpha_sr=0.1, alpha_ri=0.1, alpha_rs=0.1, p_rd=0.1, num_aug=4):
    """
    Easy Data Augmentation
    
    Args:
        text: input text
        alpha_sr: percent of words to replace with synonyms
        alpha_ri: percent of words to insert
        alpha_rs: percent of words to swap
        p_rd: probability of deleting each word
        num_aug: number of augmented sentences to generate
    """
    text = text.strip()
    words = text.split()
    num_words = len(words)
    
    augmented_texts = []
    
    # Calculate number of operations
    n_sr = max(1, int(alpha_sr * num_words))
    n_ri = max(1, int(alpha_ri * num_words))
    n_rs = max(1, int(alpha_rs * num_words))
    
    # Generate augmented texts using different techniques
    techniques = [
        lambda t: synonym_replacement(t, n_sr),
        lambda t: random_insertion(t, n_ri),
        lambda t: random_swap(t, n_rs),
        lambda t: random_deletion(t, p_rd)
    ]
    
    for _ in range(num_aug):
        technique = random.choice(techniques)
        aug_text = technique(text)
        if aug_text and aug_text != text:
            augmented_texts.append(aug_text)
    
    return augmented_texts

# Apply EDA to minority classes
print("Applying EDA to minority classes (offensive and hate)...")
minority_df_eda = df[df['label'].isin(['offensive', 'hate'])].sample(frac=0.3, random_state=42)

eda_augmented_data = []
total_eda_samples = len(minority_df_eda)
processed_eda = 0

for idx, row in minority_df_eda.iterrows():
    text = row['text']
    label = row['label']
    label_id = row['label_id']
    rationale_mask = row['rationale_mask']
    
    # Generate 2 augmented versions per text
    augmented_texts = eda(text, num_aug=2)
    
    for aug_text in augmented_texts:
        eda_augmented_data.append({
            'text': aug_text,
            'label': label,
            'label_id': label_id,
            'rationale_mask': rationale_mask
        })
    
    processed_eda += 1
    if processed_eda % 500 == 0 or processed_eda >= total_eda_samples:
        print(f"EDA Progress: {processed_eda}/{total_eda_samples} samples processed")

eda_augmented_df = pd.DataFrame(eda_augmented_data)
print(f"📊 EDA generated {len(eda_augmented_df)} new samples")

# SECTION 7: BACK-TRANSLATION FOR DATA AUGMENTATION

print("\n🔄 Applying back-translation for data augmentation...")

cache_dir = "/home/tudor.lepadatu/Avalanche/models/cache"
Path(cache_dir).mkdir(parents=True, exist_ok=True)

en_to_fr_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr", cache_dir=cache_dir)
en_to_fr_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr", cache_dir=cache_dir).to(device)
if torch.cuda.device_count() > 1:
    print(f"Using {torch.cuda.device_count()} GPUs!")
    en_to_fr_model = DataParallel(en_to_fr_model)
fr_to_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en", cache_dir=cache_dir)
fr_to_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en", cache_dir=cache_dir).to(device)
if torch.cuda.device_count() > 1:
    fr_to_en_model = DataParallel(fr_to_en_model)

def back_translate_batch(texts):
    if not texts or not isinstance(texts, list):
        return [""] * len(texts)
    inputs = en_to_fr_tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    if isinstance(en_to_fr_model, DataParallel):
        translated_tokens = en_to_fr_model.module.generate(**inputs)
    else:
        translated_tokens = en_to_fr_model.generate(**inputs)
    fr_texts = en_to_fr_tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
    inputs = fr_to_en_tokenizer(fr_texts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    if isinstance(fr_to_en_model, DataParallel):
        translated_tokens = fr_to_en_model.module.generate(**inputs)
    else:
        translated_tokens = fr_to_en_model.generate(**inputs)
    en_texts = fr_to_en_tokenizer.batch_decode(translated_tokens, skip_special_tokens=True)
    return en_texts

# Prepare dataset for batching
minority_df = df[df['label'].isin(['offensive', 'hate'])].sample(frac=0.2, random_state=42)
texts = minority_df['text'].tolist()
labels = minority_df['label'].tolist()
label_ids = minority_df['label_id'].tolist()
rationale_masks = minority_df['rationale_mask'].tolist()

# Batch processing
batch_size = 32
augmented_data = []
total_samples = len(minority_df)
processed = 0

for i in range(0, len(texts), batch_size):
    batch_texts = texts[i:i + batch_size]
    batch_results = back_translate_batch(batch_texts)
    for j, (new_text, label, label_id, rationale_mask) in enumerate(zip(batch_results, labels[i:i + batch_size], label_ids[i:i + batch_size], rationale_masks[i:i + batch_size])):
        if new_text and new_text != batch_texts[j]:
            augmented_data.append({
                'text': new_text,
                'label': label,
                'label_id': label_id,
                'rationale_mask': rationale_mask
            })
    processed += len(batch_texts)
    if processed % 100 == 0 or processed >= total_samples:
        print(f"Back-translation Progress: {processed}/{total_samples} samples processed")

augmented_df = pd.DataFrame(augmented_data)

# Combine all augmentations
df_clean = pd.concat([
    df[['text', 'label', 'label_id', 'rationale_mask']], 
    eda_augmented_df,
    augmented_df
]).reset_index(drop=True)

print(f"\n📊 Final Augmented dataset size: {len(df_clean)}")
print(f"   Original: {len(df)}")
print(f"   EDA added: {len(eda_augmented_df)}")
print(f"   Back-translation added: {len(augmented_df)}")
print(f"   Total: {len(df_clean)}")

# SECTION 8: FEATURE EXTRACTION AND DATA PREPARATION

print("\n🔎 Extracting features and preparing data...")

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000, stop_words='english', max_df=0.95, min_df=2)
X = vectorizer.fit_transform(df_clean['text']).toarray()
y = df_clean['label_id'].values

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

print(f"\n📊 Split sizes:")
print(f"   Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

X_train_tensor = torch.FloatTensor(X_train).to(device)
y_train_tensor = torch.LongTensor(y_train).to(device)
X_val_tensor = torch.FloatTensor(X_val).to(device)
y_val_tensor = torch.LongTensor(y_val).to(device)
X_test_tensor = torch.FloatTensor(X_test).to(device)
y_test_tensor = torch.LongTensor(y_test).to(device)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32)
test_loader = DataLoader(test_dataset, batch_size=32)

# SECTION 9: MLP MODEL DEFINITION

print("\n🧠 Defining MLP model...")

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

input_size = X_train.shape[1]
model = MLP(input_size).to(device)
if torch.cuda.device_count() > 1:
    model = DataParallel(model)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

# SECTION 10: MODEL TRAINING

print("\n🚀 Training MLP model...")

num_epochs = 10
best_val_loss = float('inf')
patience, trials = 10, 0

for epoch in range(num_epochs):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            val_loss += loss.item()
    val_loss /= len(val_loader)

    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        trials = 0
        torch.save(model.state_dict(), "/home/tudor.lepadatu/Avalanche/models/mlp_best_model.pth")
    else:
        trials += 1
        if trials >= patience:
            print("Early stopping triggered!")
            break

model.load_state_dict(torch.load("/home/tudor.lepadatu/Avalanche/models/mlp_best_model.pth"))
model.eval()

# SECTION 11: EVALUATION & RESULTS

print("\n📊 Evaluating on test set...")

model.eval()
test_loss = 0
correct = 0
total = 0
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        test_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += y_batch.size(0)
        correct += (predicted == y_batch).sum().item()

test_loss /= len(test_loader)
accuracy = 100 * correct / total
print(f"\n🎯 Test Results:")
print(f"  🎯 Accuracy: {accuracy:.2f}%")
print(f"  Test Loss: {test_loss:.4f}")

all_preds = []
all_labels = []
with torch.no_grad():
    for X_batch, y_batch in test_loader:
        outputs = model(X_batch)
        _, predicted = torch.max(outputs.data, 1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(y_batch.cpu().numpy())

print("\n📋 Classification Report:")
print(classification_report(all_labels, all_preds, target_names=["normal", "offensive", "hate"]))

cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["normal", "offensive", "hate"],
            yticklabels=["normal", "offensive", "hate"])
plt.title("Confusion Matrix")
plt.ylabel("True Label")
plt.xlabel("Predicted Label")
plt.show()

# SECTION 12: EXPLAINABILITY - SIMPLE KEYWORD EXTRACTION

print("\n💡 Extracting key tokens for explainability...")

def get_important_tokens(text, top_k=3):
    tokens = text.split()
    scored = [(t, len(t) + (5 if t[0].isupper() else 0)) for t in tokens if len(t) > 3]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [t[0] for t in scored[:top_k]]

test_texts = df_clean.iloc[X_test.shape[0]:X_test.shape[0]+5]['text'].tolist()
print("\n🔍 Sample Explanations:")
for i, text in enumerate(test_texts, 1):
    important = get_important_tokens(text)
    print(f"{i}. Text: {text[:80]}...")
    print(f"   Key tokens: {', '.join(important)}\n")

# SECTION 13: SAVE MODEL

print("💾 Saving model...")
torch.save(model.state_dict(), "/home/tudor.lepadatu/Avalanche/models/mlp_final_model.pth")
print("✅ Model saved to /home/tudor.lepadatu/Avalanche/models/mlp_final_model.pth")

print("\n" + "="*60)
print("🎉 PIPELINE COMPLETE!")
print("="*60)
print("\n📌 Summary:")
print(f"  • Dataset: {len(df_clean)} samples")
print(f"    - Original: {len(df)}")
print(f"    - EDA augmentation: {len(eda_augmented_df)}")
print(f"    - Back-translation: {len(augmented_df)}")
print(f"  • Model: MLP (PyTorch) fine-tuned")
print(f"  • Test Accuracy: {accuracy:.2f}%")
print(f"  • Features: Hate detection + Severity + Explainability")
print(f"  • Augmentation techniques: EDA + Back-translation")
print(f"  • GPU used: {torch.cuda.is_available()}")
print("\n✨ Ready for inference!")
