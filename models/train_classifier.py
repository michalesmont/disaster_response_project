import sys
import pandas as pd
import pickle

from sklearn.linear_model import LogisticRegression
from sqlalchemy import create_engine, inspect

import nltk
nltk.download('punkt')
nltk.download('wordnet')
nltk.download('stopwords')

from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report



# Tokenization

def tokenize(text):
    """
    Normalize, tokenize, and lemmatize text.

    Args:
        text (str): Input text

    Returns:
        list: Clean tokens
    """
    tokens = word_tokenize(text)
    lemmatizer = WordNetLemmatizer()

    clean_tokens = []
    for tok in tokens:
        tok = tok.lower().strip()
        tok = lemmatizer.lemmatize(tok)
        clean_tokens.append(tok)

    return clean_tokens


# Load data

def load_data(database_filepath):
    """
    Load data from SQLite database.

    Args:
        database_filepath (str): Path to SQLite database

    Returns:
        X (pd.Series): Feature data
        Y (pd.DataFrame): Target labels
        category_names (pd.Index): Category names
    """
    engine = create_engine(f"sqlite:///{database_filepath}")
    # Get the table names
    inspector = inspect(engine)
    table_names = inspector.get_table_names()
    print(f"Tables found: {table_names}")

    # Pick the correct table
    table_name = table_names[0]
    print(f"Reading table: {table_name}")

    df = pd.read_sql_table(table_name, engine)

    X = df["message"]
    Y = df.iloc[:, 4:]

    # Ensure labels are numeric
    Y = Y.apply(pd.to_numeric, errors="coerce").fillna(0).astype(int)

    category_names = Y.columns.tolist()
    return X, Y, category_names

# Build model

def build_model():
    """
    Builds a machine learning pipeline with:
    - TF-IDF text vectorization
    - Multi-output Logistic Regression classifier
    - GridSearchCV for hyperparameter tuning
     """

    # Create a pipeline that first vectorizes text, then applies a classifier
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                tokenizer=tokenize,     # custom tokenizer with lemmatization
                max_features=20000,     # limit vocabulary size to reduce model size
                min_df=2,               # ignore very rare words
                max_df=0.9              # ignore very common words
            )
        ),
        (
            "clf",
            MultiOutputClassifier(
                LogisticRegression(
                    max_iter=1000,       # ensure convergence
                    solver="lbfgs"       # stable solver for multinomial problems
                )
            )
        )
    ])

    # Define hyperparameters to tune using GridSearchCV
    # The grid is intentionally small to keep training time reasonable
    parameters = {
        "clf__estimator__C": [0.5, 1.0],            # regularization strength
        "clf__estimator__class_weight": [
            None,
            "balanced"                              # helps with imbalanced labels
        ]
    }

    # Wrap the pipeline in GridSearchCV
    model = GridSearchCV(
        estimator=pipeline,
        param_grid=parameters,
        cv=3,                                      # 3-fold cross-validation
        n_jobs=-1,                                 # use all available CPU cores
        verbose=2                                  # show training progress
    )

    return model


# Evaluate model

def evaluate_model(model, X_test, Y_test, category_names):
    """
    Evaluate model performance on test set.

    Args:
        model: Trained model
        X_test (pd.Series): Test features
        Y_test (pd.DataFrame): Test labels
        category_names (list): Category names
    """
    Y_pred = model.predict(X_test)

    for i, col in enumerate(category_names):
        print(f"\nCategory: {col}")
        print(classification_report(Y_test.iloc[:, i], Y_pred[:, i]))


# Save model

def save_model(model, model_filepath):
    """
    Save trained model as pickle file.

    Args:
        model: Trained model
        model_filepath (str): Path to save model
    """
    with open(model_filepath, "wb") as f:
        pickle.dump(model.best_estimator_, f)


# Main execution

def main():
    if len(sys.argv) == 3:
        database_filepath, model_filepath = sys.argv[1:]

        print("Loading data...")
        print(f"    DATABASE: {database_filepath}")
        X, Y, category_names = load_data(database_filepath)

        X_train, X_test, Y_train, Y_test = train_test_split(
            X, Y, test_size=0.2, random_state=42
        )

        print("Building model...")
        model = build_model()

        print("Training model...")
        model.fit(X_train, Y_train)

        print("Evaluating model...")
        evaluate_model(model, X_test, Y_test, category_names)

        print("Saving model...")
        save_model(model, model_filepath)

        print("Trained model saved!")

    else:
        print(
            "Please provide the filepath of the disaster messages database "
            "and the filepath of the pickle file to save the model.\n\n"
            "Example: python train_classifier.py data/DisasterResponse.db models/classifier.pkl"
        )


if __name__ == "__main__":
    main()