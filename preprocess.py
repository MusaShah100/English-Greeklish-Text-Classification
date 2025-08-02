import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords
import string
import unicodedata

# Download required NLTK data
print("Downloading NLTK resources...")
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')
nltk.download('averaged_perceptron_tagger')
nltk.download('punkt_tab')

class TextPreprocessor:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))
        
    def clean_text(self, text):
        """Basic text cleaning"""
        if not isinstance(text, str):
            return ""
            
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'https?://\S+|www\.\S+', '', text)
        
        # Remove HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Remove special characters and numbers, but keep Greek letters
        text = re.sub(r'[^a-zA-Zα-ωΑ-Ω\s.,!?]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def tokenize(self, text):
        """Tokenize text into words"""
        try:
            return word_tokenize(text)
        except LookupError:
            # Fallback to simple space-based tokenization if NLTK tokenization fails
            return text.split()
    
    def remove_stopwords(self, tokens):
        """Remove stopwords from token list"""
        return [token for token in tokens if token.lower() not in self.stop_words]
    
    def lemmatize_tokens(self, tokens):
        """Lemmatize tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def process_text(self, text):
        """Complete text processing pipeline"""
        # Clean text
        cleaned_text = self.clean_text(text)
        
        # Tokenize
        tokens = self.tokenize(cleaned_text)
        
        # Remove stopwords
        tokens = self.remove_stopwords(tokens)
        
        # Lemmatize
        tokens = self.lemmatize_tokens(tokens)
        
        # Join tokens back into text
        processed_text = ' '.join(tokens)
        
        return processed_text

def main():
    # Load the data
    print("Loading data...")
    df = pd.read_csv('data/scraped_texts.csv')
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Process each text
    print("Processing texts...")
    df['processed_text'] = df['text'].apply(preprocessor.process_text)
    
    # Calculate text length (word count) for filtering
    df['text_length'] = df['processed_text'].apply(lambda x: len(x.split()))
    
    # Filter out very short texts (less than 3 words)
    df = df[df['text_length'] >= 3].copy()
    
    # Drop the text_length column as it's no longer needed
    df = df.drop('text_length', axis=1)
    
    # Save processed data
    output_file = 'data/processed_texts.csv'
    print(f"Saving processed data to {output_file}...")
    df.to_csv(output_file, index=False)
    
    # Print statistics
    print("\nProcessing Statistics:")
    print(f"Total number of texts: {len(df)}")
    print(f"Number of Greeklish texts: {len(df[df['label'] == 'greeklish'])}")
    print(f"Number of English texts: {len(df[df['label'] == 'english'])}")
    print("\nSample processed texts:")
    print(df[['processed_text', 'label']].head())

if __name__ == "__main__":
    main() 