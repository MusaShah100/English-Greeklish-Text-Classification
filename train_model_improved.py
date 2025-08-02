import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, Bidirectional, LSTM, Dense, Dropout, BatchNormalization, Conv1D, GlobalMaxPooling1D
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

class TextClassifier:
    def __init__(self, max_words=10000, max_len=200, embedding_dim=100):
        self.max_words = max_words
        self.max_len = max_len
        self.embedding_dim = embedding_dim
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.model = None
        
    def load_data(self):
        """Load and preprocess the data"""
        print("Loading data...")
        df = pd.read_csv('data/processed_texts.csv')
        
        # Calculate class weights
        total = len(df)
        n_english = len(df[df['label'] == 'english'])
        n_greeklish = len(df[df['label'] == 'greeklish'])
        
        self.class_weights = {
            0: total / (2 * n_english),  # English
            1: total / (2 * n_greeklish)  # Greeklish
        }
        
        print(f"Class weights: {self.class_weights}")
        
        # Convert labels to numeric
        label_map = {'english': 0, 'greeklish': 1}
        df['label'] = df['label'].map(label_map)
        
        return df['processed_text'].values, df['label'].values
    
    def prepare_sequences(self, texts):
        """Convert texts to sequences and pad them"""
        print("Preparing sequences...")
        self.tokenizer.fit_on_texts(texts)
        sequences = self.tokenizer.texts_to_sequences(texts)
        padded_sequences = pad_sequences(sequences, maxlen=self.max_len, 
                                       padding='post', truncating='post')
        return padded_sequences
    
    def build_model(self):
        """Build an improved model with CNN and BiLSTM"""
        print("Building model...")
        self.model = Sequential([
            # Embedding layer
            Embedding(self.max_words, self.embedding_dim, input_length=self.max_len),
            BatchNormalization(),
            
            # CNN layers for n-gram feature extraction
            Conv1D(128, 3, activation='relu', padding='same'),
            BatchNormalization(),
            Conv1D(128, 4, activation='relu', padding='same'),
            BatchNormalization(),
            Conv1D(128, 5, activation='relu', padding='same'),
            BatchNormalization(),
            
            # BiLSTM layers
            Bidirectional(LSTM(64, return_sequences=True)),
            Dropout(0.4),
            BatchNormalization(),
            
            Bidirectional(LSTM(32)),
            Dropout(0.4),
            BatchNormalization(),
            
            # Dense layers
            Dense(64, activation='relu'),
            Dropout(0.4),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(0.4),
            BatchNormalization(),
            
            # Output layer
            Dense(1, activation='sigmoid')
        ])
        
        # Use a lower learning rate
        optimizer = Adam(learning_rate=0.0001)
        
        self.model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        )
        
        return self.model
    
    def train_model(self, X_train, y_train, X_val, y_val):
        """Train the model with early stopping and class weights"""
        print("Training model...")
        
        # Create callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        model_checkpoint = ModelCheckpoint(
            'models/best_model_improved.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max'
        )
        
        # Train the model with class weights
        history = self.model.fit(
            X_train, y_train,
            epochs=100,
            batch_size=32,
            validation_data=(X_val, y_val),
            callbacks=[early_stopping, model_checkpoint],
            class_weight=self.class_weights,
            verbose=1
        )
        
        return history
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the model and print metrics"""
        print("\nEvaluating model...")
        y_pred = (self.model.predict(X_test) > 0.5).astype(int)
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['English', 'Greeklish']))
        
        # Create confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['English', 'Greeklish'],
                    yticklabels=['English', 'Greeklish'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('analysis_results/confusion_matrix_improved.png')
        plt.close()
    
    def plot_training_history(self, history):
        """Plot training history"""
        print("Plotting training history...")
        
        # Plot accuracy
        plt.figure(figsize=(12, 4))
        plt.subplot(1, 2, 1)
        plt.plot(history.history['accuracy'], label='Training Accuracy')
        plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
        plt.title('Model Accuracy')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        
        # Plot loss
        plt.subplot(1, 2, 2)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.title('Model Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        
        plt.tight_layout()
        plt.savefig('analysis_results/training_history_improved.png')
        plt.close()

def main():
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('analysis_results', exist_ok=True)
    
    # Initialize classifier
    classifier = TextClassifier()
    
    # Load and prepare data
    texts, labels = classifier.load_data()
    sequences = classifier.prepare_sequences(texts)
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        sequences, labels, test_size=0.2, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    # Build and train model
    model = classifier.build_model()
    history = classifier.train_model(X_train, y_train, X_val, y_val)
    
    # Evaluate model
    classifier.evaluate_model(X_test, y_test)
    
    # Plot training history
    classifier.plot_training_history(history)
    
    print("\nTraining completed! Results have been saved to the 'analysis_results' directory.")
    print("The best model has been saved to 'models/best_model_improved.h5'")

if __name__ == "__main__":
    main() 