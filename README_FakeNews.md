# 🕵️ Fake News Detector — NLP + Machine Learning

> Detects fake vs real news articles using Natural Language Processing and Machine Learning  
> Built with Python, Scikit-learn, NLTK, and Matplotlib | Dataset: Kaggle (44,898 articles)

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| **Passive Aggressive Classifier** | **99.76%** | 1.00 | 1.00 | 0.998 |
| Logistic Regression | 99.45% | 0.99 | 0.99 | 0.995 |
| Naive Bayes | 96.06% | 0.96 | 0.96 | 0.962 |

**5-Fold Cross Validation: 99.72% ± 0.06%**

---

## 🚀 Features

- ✅ Real-world dataset — 44,898 news articles from Kaggle
- ✅ Full text preprocessing pipeline (URL removal, stopwords, normalization)
- ✅ TF-IDF vectorization with bigrams (10,000 features)
- ✅ 3 ML models trained and compared
- ✅ 9-panel results dashboard with visualizations
- ✅ Live prediction on custom input text
- ✅ 5-Fold Cross Validation

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.x | Core language |
| Pandas & NumPy | Data loading and manipulation |
| NLTK | Text preprocessing & stopwords |
| Scikit-learn | TF-IDF + ML models + evaluation |
| Matplotlib & Seaborn | Visualizations & dashboard |

---

## 📁 Project Structure

```
fake-news-detector/
├── fake_news_detector.py    # Complete pipeline
├── Fake.csv                 # Kaggle fake news dataset
├── True.csv                 # Kaggle real news dataset
├── results_dashboard.png    # 9-panel output dashboard
└── README.md
```

---

## ⚙️ How to Run

```bash
# 1. Clone the repo
git clone https://github.com/Areesha-Aziz/fake-news-detector.git
cd fake-news-detector

# 2. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn nltk

# 3. Download NLTK data
python3 -c "import nltk; nltk.download('stopwords')"

# 4. Add dataset files (Fake.csv & True.csv from Kaggle)
# https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

# 5. Run the project
python3 fake_news_detector.py
```

---

## 🔍 How It Works

```
Raw Text
   ↓
Clean Text (lowercase, remove URLs, punctuation, stopwords)
   ↓
TF-IDF Vectorization (10,000 features, bigrams)
   ↓
Train 3 ML Models
   ↓
Evaluate & Compare (accuracy, F1, ROC, cross-validation)
   ↓
Live Prediction ✅
```

---

## 📈 Results Dashboard

![Results Dashboard](results_dashboard.png)

---

## 👩‍💻 Author

**Areesha Aziz**  
BS Computer Science — FAST-NUCES (2023–Present)  
[GitHub](https://github.com/Areesha-Aziz) • [LinkedIn](https://www.linkedin.com/in/areesha-aziz-630ab8321)
