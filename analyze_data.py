import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from collections import Counter
import string
import re
from nltk.tokenize import word_tokenize
import nltk
from nltk.corpus import stopwords
import os

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')

class TextAnalyzer:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        
    def load_data(self):
        """Load the processed text data"""
        print("Loading data...")
        return pd.read_csv('data/processed_texts.csv')
    
    def create_wordcloud(self, texts, title, output_path):
        """Create and save word cloud"""
        print(f"Generating word cloud for {title}...")
        text = ' '.join(texts)
        wordcloud = WordCloud(width=1600, height=800, 
                            background_color='white',
                            max_words=100,
                            stopwords=self.stop_words,
                            min_font_size=10).generate(text)
        
        plt.figure(figsize=(16, 8))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title(title)
        plt.savefig(output_path)
        plt.close()
    
    def analyze_word_frequencies(self, texts, label, output_path):
        """Analyze and plot word frequencies"""
        print(f"Analyzing word frequencies for {label}...")
        words = []
        for text in texts:
            words.extend(word_tokenize(text.lower()))
        
        # Remove stopwords and punctuation
        words = [word for word in words if word not in self.stop_words and word not in string.punctuation]
        
        # Count frequencies
        word_freq = Counter(words)
        
        # Get top 20 words
        top_words = dict(word_freq.most_common(20))
        
        # Create bar plot
        plt.figure(figsize=(15, 6))
        plt.bar(top_words.keys(), top_words.values())
        plt.xticks(rotation=45, ha='right')
        plt.title(f'Top 20 Most Common Words in {label} Texts')
        plt.xlabel('Words')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
    
    def analyze_character_frequencies(self, texts, label, output_path):
        """Analyze and plot character frequencies"""
        print(f"Analyzing character frequencies for {label}...")
        chars = []
        for text in texts:
            chars.extend(list(text.lower()))
        
        # Count frequencies
        char_freq = Counter(chars)
        
        # Get top 20 characters
        top_chars = dict(char_freq.most_common(20))
        
        # Create bar plot
        plt.figure(figsize=(15, 6))
        plt.bar(top_chars.keys(), top_chars.values())
        plt.xticks(rotation=45, ha='right')
        plt.title(f'Top 20 Most Common Characters in {label} Texts')
        plt.xlabel('Characters')
        plt.ylabel('Frequency')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
    
    def analyze_text_lengths(self, df, output_path):
        """Analyze and plot text lengths"""
        print("Analyzing text lengths...")
        # Calculate text lengths
        df['text_length'] = df['processed_text'].apply(lambda x: len(x.split()))
        
        # Create box plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='label', y='text_length', data=df)
        plt.title('Text Length Distribution by Language')
        plt.xlabel('Language')
        plt.ylabel('Number of Words')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        
        # Print statistics
        print("\nText Length Statistics:")
        print(df.groupby('label')['text_length'].describe())
    
    def analyze_sentence_lengths(self, df, output_path):
        """Analyze and plot sentence lengths"""
        print("Analyzing sentence lengths...")
        # Calculate sentence lengths
        df['sentence_length'] = df['processed_text'].apply(lambda x: len(nltk.sent_tokenize(x)))
        
        # Create box plot
        plt.figure(figsize=(10, 6))
        sns.boxplot(x='label', y='sentence_length', data=df)
        plt.title('Sentence Length Distribution by Language')
        plt.xlabel('Language')
        plt.ylabel('Number of Sentences')
        plt.tight_layout()
        plt.savefig(output_path)
        plt.close()
        
        # Print statistics
        print("\nSentence Length Statistics:")
        print(df.groupby('label')['sentence_length'].describe())

def main():
    # Create output directory if it doesn't exist
    os.makedirs('analysis_results', exist_ok=True)
    
    # Initialize analyzer
    analyzer = TextAnalyzer()
    
    # Load data
    df = analyzer.load_data()
    
    # Analyze each language separately
    for label in ['greeklish', 'english']:
        texts = df[df['label'] == label]['processed_text']
        
        # Generate word clouds
        analyzer.create_wordcloud(texts, 
                                f'Word Cloud for {label.capitalize()} Texts',
                                f'analysis_results/{label}_wordcloud.png')
        
        # Analyze word frequencies
        analyzer.analyze_word_frequencies(texts, 
                                       label.capitalize(),
                                       f'analysis_results/{label}_word_frequencies.png')
        
        # Analyze character frequencies
        analyzer.analyze_character_frequencies(texts, 
                                            label.capitalize(),
                                            f'analysis_results/{label}_character_frequencies.png')
    
    # Analyze text lengths
    analyzer.analyze_text_lengths(df, 'analysis_results/text_length_distribution.png')
    
    # Analyze sentence lengths
    analyzer.analyze_sentence_lengths(df, 'analysis_results/sentence_length_distribution.png')
    
    print("\nAnalysis complete! Results have been saved to the 'analysis_results' directory.")

if __name__ == "__main__":
    main() 