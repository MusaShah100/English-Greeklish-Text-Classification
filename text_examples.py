import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import os

class TextExampleEvaluator:
    def __init__(self, max_words=10000, max_len=200):
        self.max_words = max_words
        self.max_len = max_len
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.model = None
        
    def load_model(self):
        """Load the trained model"""
        print("Loading trained model...")
        self.model = load_model('models/best_model_improved.h5')
        
    def fit_tokenizer(self):
        """Fit tokenizer on training data"""
        print("Fitting tokenizer on training data...")
        df = pd.read_csv('data/processed_texts.csv')
        self.tokenizer.fit_on_texts(df['processed_text'].values)
        
    def prepare_sequences(self, texts):
        """Convert texts to sequences and pad them"""
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len, 
                                       padding='post', truncating='post')
        return padded_sequences
    
    def predict_text(self, text):
        """Predict the language of a single text"""
        sequences = self.prepare_sequences([text])
        prediction = self.model.predict(sequences)[0][0]
        return prediction

def get_example_texts():
    """Return example texts in both English and Greeklish"""
    english_examples = [
        "Hello, how are you today?",
        "I love programming and machine learning.",
        "The weather is beautiful outside.",
        "Can you help me with my homework?",
        "I want to learn more about artificial intelligence.",
        "The cat is sleeping on the windowsill.",
        "I enjoy reading books in my free time.",
        "The restaurant serves delicious food.",
        "I need to finish my project by tomorrow.",
        "The movie was very interesting."
    ]
    
    greeklish_examples = [
        "Geia sou! Pos eisai?",
        "Thelo na matho programming.",
        "Simera einai omorfi mera.",
        "Boreis na me voitheiseis?",
        "Thelo na matho perissotera gia AI.",
        "I gata koimatai sto parathiro.",
        "Mou aresi na diavazo vivlia.",
        "To estiatorio exei nostimo fagito.",
        "Prepei na teleioso to project.",
        "I tainia itan poli endiaferousa."
    ]
    
    return english_examples, greeklish_examples

def evaluate_examples():
    """Evaluate example texts using the trained model"""
    evaluator = TextExampleEvaluator()
    evaluator.load_model()
    evaluator.fit_tokenizer()  # Fit tokenizer on training data
    
    english_examples, greeklish_examples = get_example_texts()
    
    print("\nEvaluating English Examples:")
    print("-" * 50)
    correct_english = 0
    for i, text in enumerate(english_examples, 1):
        prediction = evaluator.predict_text(text)
        is_correct = prediction <= 0.5
        if is_correct:
            correct_english += 1
        print(f"\nExample {i}:")
        print(f"Text: {text}")
        print(f"Prediction: {'Greeklish' if prediction > 0.5 else 'English'}")
        print(f"Confidence: {prediction:.2%}")
        print(f"Correct: {'Yes' if is_correct else 'No'}")
    
    print("\nEvaluating Greeklish Examples:")
    print("-" * 50)
    correct_greeklish = 0
    for i, text in enumerate(greeklish_examples, 1):
        prediction = evaluator.predict_text(text)
        is_correct = prediction > 0.5
        if is_correct:
            correct_greeklish += 1
        print(f"\nExample {i}:")
        print(f"Text: {text}")
        print(f"Prediction: {'Greeklish' if prediction > 0.5 else 'English'}")
        print(f"Confidence: {prediction:.2%}")
        print(f"Correct: {'Yes' if is_correct else 'No'}")
    
    print("\nSummary:")
    print("-" * 50)
    print(f"English Examples: {correct_english}/{len(english_examples)} correct ({correct_english/len(english_examples):.1%})")
    print(f"Greeklish Examples: {correct_greeklish}/{len(greeklish_examples)} correct ({correct_greeklish/len(greeklish_examples):.1%})")

def main():
    print("Starting example text evaluation...")
    evaluate_examples()
    print("\nEvaluation completed!")

if __name__ == "__main__":
    main() 