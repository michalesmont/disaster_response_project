# Disaster Response Pipeline Project

## 📌 Project Overview

In the aftermath of natural disasters, emergency response organizations receive thousands of messages via social media, SMS, and other communication channels. Manually categorizing these messages is slow and inefficient.

This project builds an **end-to-end data pipeline** that:
- Cleans and processes raw disaster message data (ETL pipeline)
- Trains a **multi-output machine learning classifier** to categorize messages
- Deploys the trained model in a **Flask web application** for real-time classification and data visualization

The final web app allows users to:
- Enter a disaster-related message
- Instantly see which response categories apply
- Explore visual insights from the training dataset

---

## 🧱 Project Structure

disaster_response_pipeline_project/
│
├── app/
│   ├── run.py                 # Flask application
│   └── templates/             # HTML templates (master.html, go.html)
│
├── data/
│   ├── process_data.py        # ETL pipeline
│   ├── disaster_messages.csv
│   ├── disaster_categories.csv
│   └── DisasterResponse.db    # SQLite database
│
├── models/
│   ├── train_classifier.py    # ML training pipeline
│   └── classifier.pkl         # Trained model
│
└── README.md

---

## ⚙️ Technologies Used

- **Python**
- **Pandas / NumPy**
- **NLTK** (tokenization, lemmatization)
- **Scikit-learn** (Pipeline, GridSearchCV, MultiOutputClassifier)
- **SQLite / SQLAlchemy**
- **Flask**
- **Plotly**

---

## 🚀 Instructions

1️⃣ Run the ETL Pipeline

This step cleans the raw data and stores it in a SQLite database.
```bash
python data/process_data.py data/disaster_messages.csv data/disaster_categories.csv data/DisasterResponse.db
```

2️⃣ Train the Machine Learning Model

Trains a multi-output classifier using TF-IDF + Logistic Regression, optimized with GridSearchCV, and saves the trained model.
```bash
python models/train_classifier.py data/DisasterResponse.db models/classifier.pkl
```

3️⃣ Run the Web Application

Navigate to the app directory and start the Flask server:
```bash
python run.py
```

4️⃣ Open the App in Your Browser

Visit:
```bash
http://0.0.0.0:3001/
```




