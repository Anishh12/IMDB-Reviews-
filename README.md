Movie Review Sentiment Analysis using LSTM
==========================================

This project builds a deep learning model using an LSTM neural network to perform sentiment analysis on IMDB movie reviews. The model classifies each review as either positive or negative.

Features
--------
- Downloads IMDB dataset from Kaggle
- Cleans and preprocesses text
- Tokenizes and pads sequences
- Builds an Embedding + LSTM deep learning model
- Trains and evaluates the sentiment classifier
- Saves the trained model and tokenizer
- Provides a function to predict sentiment for new reviews

Requirements
-----------
Install dependencies using:

    pip install -r requirements.txt

Recommended:
- Python 3.10
- TensorFlow 2.12

How to Run
----------
1. Ensure "IMDB Dataset.csv" is available in your project directory.
2. Run the training script or notebook containing your LSTM code.
3. After training, the model and tokenizer will be saved inside the "models" folder.

Example Prediction
------------------
    review = "This movie was fantastic!"
    print(predict_sentiment(review))

Saved Files
-----------
- models/lstm_imdb.h5  → Trained LSTM model
- models/tokenizer.pkl → Tokenizer used to convert text to sequences

Notes
-----
- TensorFlow does not support Python 3.12/3.13 on Windows.
- Recommended to use a Conda environment with Python 3.10.

