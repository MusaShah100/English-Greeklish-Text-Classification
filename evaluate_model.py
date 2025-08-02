import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

class ModelEvaluator:
    def __init__(self, max_words=10000, max_len=200):
        self.max_words = max_words
        self.max_len = max_len
        self.tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
        self.model = None
        
    def load_data(self):
        """Load the test data"""
        print("Loading data...")
        df = pd.read_csv('data/processed_texts.csv')
        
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
    
    def load_model(self):
        """Load the trained model"""
        print("Loading trained model...")
        self.model = load_model('models/best_model.h5')
    
    def evaluate_model(self, X_test, y_test):
        """Evaluate the model and generate metrics"""
        print("\nEvaluating model...")
        
        # Get predictions
        y_pred_proba = self.model.predict(X_test)
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                  target_names=['English', 'Greeklish']))
        
        # Generate and save confusion matrix
        self.plot_confusion_matrix(y_test, y_pred)
        
        # Generate and save ROC curve
        self.plot_roc_curve(y_test, y_pred_proba)
        
        # Generate and save prediction distribution
        self.plot_prediction_distribution(y_pred_proba)
        
        # Calculate and print additional metrics
        self.print_detailed_metrics(y_test, y_pred, y_pred_proba)
    
    def plot_confusion_matrix(self, y_true, y_pred):
        """Create and save confusion matrix plot"""
        print("Generating confusion matrix...")
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['English', 'Greeklish'],
                    yticklabels=['English', 'Greeklish'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('analysis_results/confusion_matrix_evaluation.png')
        plt.close()
    
    def plot_roc_curve(self, y_true, y_pred_proba):
        """Create and save ROC curve plot"""
        print("Generating ROC curve...")
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.savefig('analysis_results/roc_curve.png')
        plt.close()
    
    def plot_prediction_distribution(self, y_pred_proba):
        """Create and save prediction distribution plot"""
        print("Generating prediction distribution plot...")
        plt.figure(figsize=(10, 6))
        sns.histplot(y_pred_proba, bins=50)
        plt.title('Distribution of Model Predictions')
        plt.xlabel('Prediction Probability')
        plt.ylabel('Count')
        plt.savefig('analysis_results/prediction_distribution.png')
        plt.close()
    
    def print_detailed_metrics(self, y_true, y_pred, y_pred_proba):
        """Print detailed evaluation metrics"""
        print("\nDetailed Metrics:")
        print("-" * 50)
        
        # Calculate metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Print confusion matrix elements
        print(f"True Negatives (English correctly classified): {tn}")
        print(f"False Positives (English misclassified as Greeklish): {fp}")
        print(f"False Negatives (Greeklish misclassified as English): {fn}")
        print(f"True Positives (Greeklish correctly classified): {tp}")
        
        # Calculate and print additional metrics
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print("\nCalculated Metrics:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1-Score: {f1:.4f}")
        
        # Calculate and print class-specific metrics
        print("\nClass-specific Metrics:")
        print("English (Negative Class):")
        print(f"Precision: {tn / (tn + fn):.4f}")
        print(f"Recall: {tn / (tn + fp):.4f}")
        print(f"F1-Score: {2 * (tn / (tn + fn)) * (tn / (tn + fp)) / ((tn / (tn + fn)) + (tn / (tn + fp))):.4f}")
        
        print("\nGreeklish (Positive Class):")
        print(f"Precision: {tp / (tp + fp):.4f}")
        print(f"Recall: {tp / (tp + fn):.4f}")
        print(f"F1-Score: {2 * (tp / (tp + fp)) * (tp / (tp + fn)) / ((tp / (tp + fp)) + (tp / (tp + fn))):.4f}")

def main():
    # Create necessary directories
    os.makedirs('analysis_results', exist_ok=True)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Load data and model
    texts, labels = evaluator.load_data()
    sequences = evaluator.prepare_sequences(texts)
    evaluator.load_model()
    
    # Evaluate model
    evaluator.evaluate_model(sequences, labels)
    
    print("\nEvaluation completed! Results have been saved to the 'analysis_results' directory.")

if __name__ == "__main__":
    main() 