# Product Reviews Sentiment Analysis using Transformers

## Project Overview

This project analyzes customer product reviews and classifies them into three sentiment categories:

* **Positive**
* **Neutral**
* **Negative**

A pre-trained **Sentence Transformer (`all-MiniLM-L6-v2`)** is used to convert product reviews into meaningful numerical embeddings. These embeddings are then used with Machine Learning classification models to predict the sentiment of reviews.

## Objective

The main objective is to automatically identify customer sentiment from product reviews. This can help businesses understand customer satisfaction, identify negative feedback, and make data-driven decisions.

## Dataset

The dataset contains **1007 product reviews** with 3 columns:

* **Product ID** – Unique identifier for each product
* **Product Review** – Customer review text
* **Sentiment** – Sentiment label of the review

After removing **2 duplicate records**, the dataset contains **1005 reviews**.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Sentence Transformers
* Random Forest Classifier
* Gradient Boosting Classifier
* Matplotlib
* Seaborn

## Project Workflow

1. Load the product review dataset.
2. Check dataset shape and missing values.
3. Remove duplicate records.
4. Perform Exploratory Data Analysis (EDA).
5. Generate sentence embeddings using `all-MiniLM-L6-v2`.
6. Split the data into training and testing sets using an **80:20 split**.
7. Train Machine Learning classification models.
8. Evaluate models using **Accuracy and F1 Score**.
9. Select the best-performing model.

## Transformer Embeddings

The pre-trained **Sentence Transformer `all-MiniLM-L6-v2`** converts each product review into a **384-dimensional embedding vector**.

These embeddings capture the semantic meaning of the reviews and are used as input features for the classification models.

## Machine Learning Models

### 1. Random Forest

Random Forest was trained using the Transformer-generated embeddings.

* Training Accuracy: **100%**
* Training F1 Score: **100%**
* Test Accuracy: **86.5%**
* Test F1 Score: **81.8%**

### 2. Gradient Boosting

Gradient Boosting was also trained using the same embeddings.

* Training Accuracy: **99.88%**
* Training F1 Score: **99.87%**
* Test Accuracy: **84.1%**
* Test F1 Score: **80.3%**

## Model Evaluation

The models were evaluated using:

* **Accuracy** – Measures the overall percentage of correct predictions.
* **Weighted F1 Score** – Provides a balanced evaluation of precision and recall, especially useful because the dataset contains class imbalance.

## Best Model

**Random Forest + Sentence Transformer** was selected as the final model because it achieved better test performance and showed lower generalization error compared with Gradient Boosting.

## Key Findings

* Product reviews can be effectively represented using Transformer-based embeddings.
* The dataset has a significant **class imbalance**, with Positive reviews being much more common than Neutral and Negative reviews.
* Random Forest performed better than Gradient Boosting on the test dataset.
* Transformer embeddings combined with traditional Machine Learning provide an effective approach for sentiment classification.

## Future Improvements

The model can be further improved by:

* Using XGBoost
* Trying Support Vector Machines
* Implementing Neural Networks
* Fine-tuning Transformer models
* Adding more product reviews
* Handling class imbalance using suitable techniques
* Continuously retraining the model with new customer reviews

## Conclusion

This project demonstrates how **Transformer-based sentence embeddings and Machine Learning** can be combined to perform product review sentiment analysis. The **Random Forest + Transformer** approach achieved the best test performance among the models evaluated and can help businesses understand customer feedback at scale.
