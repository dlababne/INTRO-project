
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer


print("\n========== STEP 1: LOADING DATASET ==========")

df = pd.read_csv("data/SMS_Spam_Collection (1).csv")

print("Dataset loaded successfully!")
print("\nFirst five records:")
print(df.head())

print("\nOriginal dataset shape:")
print(df.shape)


print("\n========== STEP 2: DATA EXPLORATION ==========")

print("\nChecking missing values:")
print(df.isnull().sum())

print("\nChecking duplicate records:")
print(df.duplicated().sum())


print("\n========== STEP 3: REMOVING DUPLICATES ==========")

df = df.drop_duplicates()

print("Duplicates removed successfully!")
print("Dataset shape after removing duplicates:")
print(df.shape)

print("Duplicates remaining:")
print(df.duplicated().sum())


print("\n========== STEP 4: CLASS DISTRIBUTION ==========")

print("Number of messages in each class:")
print(df["label"].value_counts())


print("\n========== STEP 5: TEXT NORMALIZATION ==========")

print("\nConverting messages to lowercase...")
df["message"] = df["message"].str.lower()
print(df["message"].head())


print("\n========== STEP 6: REMOVING PUNCTUATION ==========")

df["message"] = df["message"].str.replace(
    r"[^\w\s]", "", regex=True
)

print(df["message"].head())


print("\n========== STEP 7: REMOVING EXTRA WHITESPACE ==========")

df["message"] = df["message"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

print(df["message"].head())

df = df[df["message"] != ""]
df = df.drop_duplicates(subset=["message"]).reset_index(drop=True)


print("\n========== STEP 8: FINAL DATA VALIDATION ==========")

print("Checking missing values after preprocessing:")
print(df.isnull().sum())

print("\nPreprocessing completed successfully!")
print("Final dataset shape:", df.shape)


print("\n========== STEP 9: TRAIN/TEST SPLIT ==========")

X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


print("\n========== STEP 10: TF-IDF FEATURE EXTRACTION ==========")

tfidf = TfidfVectorizer()

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF feature extraction completed!")

print("\nTraining feature matrix shape:")
print(X_train_tfidf.shape)

print("\nTesting feature matrix shape:")
print(X_test_tfidf.shape)

print("\nNumber of vocabulary features:")
print(len(tfidf.get_feature_names_out()))


print("\n========== STEP 11: FINAL VALIDATION ==========")

print("Training features:", X_train_tfidf.shape)
print("Testing features:", X_test_tfidf.shape)

print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)

print("\nAll preprocessing and data preparation steps completed!")
