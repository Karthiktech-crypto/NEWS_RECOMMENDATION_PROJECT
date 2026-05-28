# 📰 News Recommendation Project

A machine learning-powered news recommendation system with intelligent fake news detection and political bias filtering. Built with Streamlit, scikit-learn, and NLP techniques for personalized content delivery.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)

## 🎯 Features

- **Content-Based Recommendations**: Uses TF-IDF vectorization and cosine similarity to recommend similar articles
- **Fake News Detection**: Machine learning classifier to identify unreliable news sources
- **Political Bias Detection**: Analyzes articles for political polarization
- **Interactive Dashboard**: Streamlit-based web interface for easy interaction
- **Data Visualization**: Interactive charts and insights using Plotly
- **Text Preprocessing**: Advanced NLP preprocessing with NLTK

## 📊 Project Structure

```
news_recommendation_project/
├── app.py                      # Main Streamlit application
├── recommendation.py           # Content-based recommendation engine
├── preprocess.py              # NLP text preprocessing module
├── train_fake_news.py         # Fake news model training script
├── utils.py                   # Utility functions and helpers
├── requirements.txt           # Python dependencies
├── datasets/
│   ├── fake_or_real.csv       # Fake news classification dataset
│   └── political_bias.csv     # Political bias dataset
└── models/
    ├── fake_news_model.pkl    # Trained fake news classifier
    └── bias_model.pkl         # Trained bias detection model
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Karthiktech-crypto/NEWS_RECOMMENDATION_PROJECT.git
   cd news_recommendation_project
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download NLTK data** (required for text preprocessing)
   ```bash
   python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```

### Running the Application

Start the Streamlit web application:

```bash
streamlit run app.py
```

The application will open in your default browser at `http://localhost:8501`

## 🔧 Core Components

### 1. **Recommendation Engine** (`recommendation.py`)
- `ContentBasedRecommender` class for similarity-based recommendations
- TF-IDF vectorization with max 1000 features
- Cosine similarity scoring for article matching
- Personalized feed with bias filtering

### 2. **Text Preprocessing** (`preprocess.py`)
- `NLPPreprocessor` class for text cleaning
- Tokenization and stopword removal
- Lemmatization using NLTK
- Text normalization and cleaning

### 3. **Model Training** (`train_fake_news.py`)
- SGDClassifier with hinge loss for fake news detection
- TF-IDF vectorization (5000 features, bigrams)
- Trained on real/fake news dataset
- Model persistence with pickle

### 4. **Utilities** (`utils.py`)
- Dataset loading and management
- Model serialization (save/load pickle models)
- File path management
- Data validation

## 📈 Models

### Fake News Classifier
- **Algorithm**: SGDClassifier (Stochastic Gradient Descent)
- **Features**: TF-IDF vectors with unigrams and bigrams
- **Dataset**: fake_or_real.csv
- **Performance**: High accuracy on held-out test set

### Political Bias Detector
- **Algorithm**: Multinomial Naive Bayes
- **Features**: TF-IDF vectorization
- **Dataset**: political_bias.csv
- **Use Case**: Balance reader exposure to different viewpoints

## 📦 Dependencies

```
streamlit>=1.30.0
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.2.0
nltk>=3.8.0
plotly>=5.15.0
matplotlib>=3.7.0
```

## 💡 Usage Examples

### Basic Recommendation
```python
from recommendation import ContentBasedRecommender
import pandas as pd

# Load your news dataset
df = pd.read_csv('datasets/fake_or_real.csv')

# Initialize recommender
recommender = ContentBasedRecommender(df)

# Get similar articles
recommendations = recommender.get_similar_recommendations(article_id=0, top_n=5)
print(recommendations)
```

### Fake News Detection
```python
from utils import load_pickle_model
from preprocess import NLPPreprocessor

# Load trained model
model_data = load_pickle_model('fake_news_model.pkl')
vectorizer = model_data['vectorizer']
classifier = model_data['classifier']

# Preprocess text
nlp = NLPPreprocessor()
cleaned_text = nlp.clean_text("Your news article text here")

# Predict
vector = vectorizer.transform([cleaned_text])
prediction = classifier.predict(vector)
```

## 📊 Datasets

- **fake_or_real.csv**: Real and fake news articles with labels
- **political_bias.csv**: Articles labeled with political bias information

Both datasets are preprocessed and ready for model training.

## 🎓 Technical Details

- **Vectorization**: TF-IDF (Term Frequency-Inverse Document Frequency)
- **Similarity Metric**: Cosine Similarity
- **Classification**: SGDClassifier with passive-aggressive learning
- **Text Processing**: NLTK with custom NLP pipeline
- **Web Framework**: Streamlit for rapid prototyping

## 📝 Training New Models

To retrain models with updated data:

```bash
python train_fake_news.py
```

This will:
1. Load the fake_or_real.csv dataset
2. Preprocess all text
3. Train the classifier
4. Save the model to models/fake_news_model.pkl

## 🤝 Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## 📄 License

This project is licensed under the MIT License - see LICENSE file for details.

## 👨‍💻 Author

**Karthiktech-crypto**

## 🙏 Acknowledgments

- scikit-learn for machine learning algorithms
- Streamlit for the web framework
- NLTK for natural language processing
- Plotly for interactive visualizations

## 📧 Contact

For questions or feedback, please open an issue on the GitHub repository.

---

**Last Updated**: May 28, 2026
