# Fake News Detection with Logistic Regression

This project builds a simple NLP pipeline to classify news articles as real or fake using TF-IDF features and a Logistic Regression classifier.

## Overview

- Loads `news.csv` containing news article metadata and labels.
- Handles missing values by filling empty author/title fields with blank strings.
- Combines `author` and `title` into a single `content` field.
- Cleans and normalizes text:
  - Removes non-letter characters.
  - Converts to lowercase.
  - Removes English stopwords.
  - Applies Porter stemming.
- Converts text to numerical features using `TfidfVectorizer`.
- Splits the data into train and test sets with stratification.
- Trains a Logistic Regression model to predict `label` (0 = real, 1 = fake).
- Evaluates performance using accuracy on both train and test sets.
- Includes a small predictive system to classify a sample news item.

## Files

- `fake_news_detection.ipynb` (or `.py`) – main code for preprocessing, training, and evaluation.
- `news.csv` – dataset of news articles with labels.
- `requirements.txt` – Python dependencies.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
