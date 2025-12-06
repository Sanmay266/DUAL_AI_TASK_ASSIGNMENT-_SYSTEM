import pandas as pd
import nltk
from sklearn.feature_extraction.text import TfidfVectorizer
import re, os
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import numpy as np

# Download stopwords + lemmatizer data if first time
nltk.download('stopwords')
nltk.download('wordnet')

# File path
input_path = r"C:\project\task_assignment\data\task_assignment_dataset.xlsx"
output_dir = r"C:\project\task_assignment\outputs"
os.makedirs(output_dir, exist_ok=True)

# Read dataset
df = pd.read_excel(input_path)

# Check if required columns exist
required = ['name', 'role', 'skills', 'exp_years']
for col in required:
    if col not in df.columns:
        raise Exception(f"Missing column: {col}")

# Step 1: Create 'task_description' column
def generate_task(row):
    role = str(row['role'])
    skills = str(row['skills'])
    exp = str(row['exp_years'])
    return f"{role} with skills in {skills}, having {exp} years of experience."

df["task_description"] = df.apply(generate_task, axis=1)

# Step 2: Clean text
lemmatizer = WordNetLemmatizer()
stops = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z\s]', '', text.lower())
    words = [lemmatizer.lemmatize(w) for w in text.split() if w not in stops]
    return " ".join(words)

df["cleaned_text"] = df["task_description"].apply(clean_text)

# Step 3: TF-IDF feature extraction
vectorizer = TfidfVectorizer(max_features=200)
tfidf_matrix = vectorizer.fit_transform(df["cleaned_text"]).toarray()

# Save TF-IDF and cleaned file
np.save(os.path.join(output_dir, "tfidf_features.npy"), tfidf_matrix)
df.to_csv(os.path.join(output_dir, "preprocessed_dataset.csv"), index=False)

print("✅ NLP Preprocessing complete!")
print(f"Processed file saved at: {output_dir}")
