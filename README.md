# English-Greeklish Text Classification Project

This project is an NLP (Natural Language Processing) system designed to classify text as either English or Greeklish (Greek language written with Latin characters). The system uses a Bidirectional LSTM neural network model to perform the classification.

---

## 📌 Project Overview

The project implements a complete machine learning pipeline for text classification:

1. **Data Collection**: Web scraping from various English and Greek news sources  
2. **Data Preprocessing**: Text cleaning, tokenization, and preparation for model training  
3. **Model Training**: Building and training a BiLSTM neural network  
4. **Model Evaluation**: Comprehensive evaluation with various metrics  
5. **Data Analysis**: Visualization and analysis of text characteristics  

---

## 📁 Project Structure

```
├── analyze_data.py           # Text analysis and visualization  
├── data/                     # Directory containing dataset files  
├── evaluate_model.py         # Model evaluation and metrics generation  
├── preprocess.py             # Text preprocessing pipeline  
├── requirements.txt          # Project dependencies  
├── text_examples.py          # Example texts for testing  
├── text_scraper.py           # Web scraping for data collection  
├── train_model.py            # Model training implementation  
├── train_model_improved.py   # Enhanced model training implementation  
└── analysis_results/         # Generated visualizations and analysis outputs  
```

---

## 🚀 Features

- **Text Scraping**: Collects text samples from various online sources  
- **Text Preprocessing**: Cleans and normalizes text data  
- **BiLSTM Model**: Uses bidirectional LSTM with word embeddings for classification  
- **Comprehensive Evaluation**: Includes confusion matrix, ROC curve, and classification reports  
- **Data Visualization**: Word clouds, character/word frequencies, text length distributions  

---

## 📦 Requirements

The project requires **Python 3.6+** and the following libraries:

- TensorFlow  
- Pandas  
- NumPy  
- NLTK  
- Matplotlib  
- Seaborn  
- Scrapy  
- BeautifulSoup  
- WordCloud  

Install dependencies using:

```bash
pip install -r requirements.txt
```

---

## 🔧 Usage

### 1. Data Collection

```bash
python text_scraper.py
```

### 2. Data Preprocessing

```bash
python preprocess.py
```

### 3. Data Analysis

```bash
python analyze_data.py
```

### 4. Model Training

```bash
python train_model.py
```

Or use the improved training script:

```bash
python train_model_improved.py
```

### 5. Model Evaluation

```bash
python evaluate_model.py
```

---

## 📊 Results

The model achieves high accuracy in distinguishing between English and Greeklish texts.  
Evaluation metrics and visualizations are saved in the `analysis_results/` directory.

---

## 📄 License

This project is available for **educational and research purposes**.

---

## 👨‍💻 Author

**Syed Moosa Ali**
