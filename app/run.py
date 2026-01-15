import json
import os

import plotly
import pandas as pd
import joblib

from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

from flask import Flask
from flask import render_template, request, jsonify
from plotly.graph_objs import Bar
from sqlalchemy import create_engine, inspect


app = Flask(__name__)

def tokenize(text):
    tokens = word_tokenize(text)
    lemmatizer = WordNetLemmatizer()

    clean_tokens = []
    for tok in tokens:
        clean_tok = lemmatizer.lemmatize(tok).lower().strip()
        clean_tokens.append(clean_tok)

    return clean_tokens


# load data

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DB_PATH = os.path.join(BASE_DIR, "data", "DisasterResponse.db")

engine = create_engine(f"sqlite:///{DB_PATH}")

inspector = inspect(engine)
table_name = inspector.get_table_names()[0]

df = pd.read_sql_table(table_name, engine)


# load model
MODEL_PATH = os.path.join(BASE_DIR, "models", "classifier.pkl")
model = joblib.load(MODEL_PATH)


# index webpage displays cool visuals and receives user input text for model
@app.route('/')
@app.route('/index')
def index():
    # 1. Genre distribution
    genre_counts = df['genre'].value_counts()
    genre_names = genre_counts.index.tolist()
    genre_values = genre_counts.values.tolist()

    # 2. Category columns
    category_df = df.iloc[:, 4:]

    # Top 10 categories by total count
    category_counts = (category_df.sum().sort_values(ascending=False).head(10))

    # 3. Create graphs
    labels_per_message = category_df.sum(axis=1)

    complexity_counts = (labels_per_message.value_counts().sort_index())

    graphs = [
        # Graph 1: Genre distribution
        {
            'data': [
                Bar(
                    x=genre_names,
                    y=genre_values
                )
            ],
            'layout': {
                'title': 'Distribution of Message Genres',
                'yaxis': {'title': 'Number of Messages'},
                'xaxis': {'title': 'Genre'}
            }
        },

        # Graph 2: Top categories by count
        {
            'data': [
                Bar(
                    x=category_counts.index.tolist(),
                    y=category_counts.values.tolist()
                )
            ],
            'layout': {
                'title': 'Top 10 Disaster Categories by Message Count',
                'yaxis': {'title': 'Number of Messages'},
                'xaxis': {'title': 'Category', 'tickangle': -45},
                'margin': {'b': 150}
            }
        },

        # Graph 3: Message label complexity
        {
            'data': [
                Bar(
                    x=complexity_counts.index.tolist(),
                    y=complexity_counts.values.tolist()
                )
            ],
            'layout': {
                'title': 'Message Complexity: Number of Categories per Message',
                'yaxis': {'title': 'Number of Messages'},
                'xaxis': {'title': 'Number of Categories Assigned'}
            }
        }
    ]

    # 4. Encode graphs
    ids = [f"graph-{i}" for i in range(len(graphs))]
    graphJSON = json.dumps(graphs, cls=plotly.utils.PlotlyJSONEncoder)

    return render_template(
        'master.html',
        ids=ids,
        graphJSON=graphJSON
    )

@app.route('/go')
def go():
    # save user input in query
    query = request.args.get('query', '') 

    # use model to predict classification for query
    classification_labels = model.predict([query])[0]
    classification_results = dict(zip(df.columns[4:], classification_labels))

    # This will render the go.html Please see that file. 
    return render_template('go.html', query=query, classification_result=classification_results)

def main():
    app.run(host='0.0.0.0', port=3001, debug=True)


if __name__ == '__main__':
    main()