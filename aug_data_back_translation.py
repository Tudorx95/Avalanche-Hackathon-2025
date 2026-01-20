
from transformers import MarianTokenizer, MarianMTModel

en_to_fr_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
en_to_fr_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
fr_to_en_tokenizer = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
fr_to_en_model = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en")

def back_translate(text):
    if not text or not isinstance(text, str):
        return text
    inputs = en_to_fr_tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    translated_tokens = en_to_fr_model.generate(**inputs)
    fr_text = en_to_fr_tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    inputs = fr_to_en_tokenizer(fr_text, return_tensors="pt", padding=True, truncation=True, max_length=128)
    translated_tokens = fr_to_en_model.generate(**inputs)
    en_text = fr_to_en_tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
    return en_text

augmented_data = []
for label in ['offensive', 'hate']:
    minority_df = df[df['label'] == label].sample(frac=0.2, random_state=42)
    for idx, row in minority_df.iterrows():
        new_text = back_translate(row['text'])
        if new_text and new_text != row['text']:
            augmented_data.append({
                'text': new_text,
                'label': row['label'],
                'label_id': row['label_id'],
                'rationale_mask': row['rationale_mask']
            })

augmented_df = pd.DataFrame(augmented_data)
df_clean = pd.concat([df[['text', 'label', 'label_id', 'rationale_mask']], augmented_df]).reset_index(drop=True)
print(f"📊 Augmented dataset size: {len(df_clean)} (original: {len(df)}, added: {len(augmented_df)})")

