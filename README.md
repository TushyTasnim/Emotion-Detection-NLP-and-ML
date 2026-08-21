# 😊 Emotion Detection Using NLP and Machine Learning

## 📌 Project Overview

Emotion Detection is an NLP-based machine learning project that identifies human emotions from text input.

The objective of this project is to build a system that can analyze textual expressions and classify them into different emotional categories using Natural Language Processing (NLP) techniques.

The project includes the complete machine learning workflow:

- Data preprocessing
- Text cleaning
- Feature extraction
- Model training
- Model comparison
- Model evaluation
- Deployment using Streamlit


The model classifies text into six emotion categories:

- 😊 Joy
- 😢 Sadness
- 😡 Anger
- 😨 Fear
- ❤️ Love
- 😲 Surprise


---

# 🎯 Project Objective

The main goal of this project is to develop an automated emotion classification system that can understand emotional patterns from text data.

The project explores different traditional machine learning approaches and identifies the best-performing model for text-based emotion classification.

---

# 🏗️ Machine Learning Pipeline

The complete workflow of the project:

```
Raw Text Input
        |
        ↓
Text Preprocessing
        |
        ↓
Negation Handling
        |
        ↓
TF-IDF Feature Extraction
        |
        ↓
Linear Support Vector Machine (SVM)
        |
        ↓
Emotion Prediction
```


---

# 📂 Dataset

The model was trained on a text emotion classification dataset.

The dataset contains:

- Text sentences
- Corresponding emotion labels
- Multiple emotion classes


The task is formulated as a:

**Multi-class Text Classification Problem**

where the model learns patterns from text expressions and predicts the corresponding emotion category.


---

# 🧹 Data Preprocessing

Text data requires preprocessing before it can be used for machine learning.

The following preprocessing steps were applied:


## 1. Lowercase Conversion

All text was converted into lowercase to maintain consistency.

Example:

```
I Feel Happy
```

becomes:

```
i feel happy
```


## 2. Punctuation Removal

Unnecessary punctuation marks were removed to reduce noise in the text.


## 3. Number Removal

Numerical characters were removed because they generally provide limited information for emotion classification.


## 4. Emoji Removal

Emojis were removed during preprocessing to maintain a consistent text representation.


## 5. Negation Handling

Negation words can completely change emotional meaning.

Examples:

```
I am happy
```

and

```
I am not happy
```

contain similar words but represent different emotional meanings.

Therefore, negation handling was applied to preserve important context.


---

# 🔤 Feature Extraction

## TF-IDF Vectorization

Machine learning models cannot directly understand text.

Therefore, text sentences were converted into numerical vectors using:

**TF-IDF (Term Frequency-Inverse Document Frequency)**


The final configuration:

```python
TfidfVectorizer(
    ngram_range=(1,3),
    sublinear_tf=True,
    max_features=70000,
    min_df=2
)
```


Using n-grams helps the model capture meaningful word combinations:

Examples:

```
not happy
feel lonely
very excited
never scared
```


---

# 🤖 Model Development

Several machine learning algorithms were tested:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine


The final selected model:

## Linear Support Vector Machine (LinearSVC)


Configuration:

```python
LinearSVC(
    C=1.5,
    class_weight="balanced"
)
```


## Why Linear SVM?

Linear SVM was selected because:

- It performs well on high-dimensional text data
- It works effectively with TF-IDF features
- It is computationally efficient
- It provides strong performance for traditional NLP classification tasks


---

# 📊 Model Evaluation

The models were evaluated using:

- Accuracy Score
- Test set prediction performance


Among the tested approaches,:

```
TF-IDF + Linear SVM
```

provided the best performance.


---

# 🌐 Streamlit Deployment

The trained model was deployed using Streamlit.

The application allows users to:

- Enter text input
- Automatically preprocess the text
- Predict the emotion category
- Interact with the model through a web interface


## Run Application

Install dependencies:

```bash
pip install -r requirements.txt
```


Run Streamlit:

```bash
streamlit run app.py
```


---

# 📁 Project Structure

```
Emotion-Detection-NLP/

│
├── app.py
│   └── Streamlit application
│
├── emotion_detection.ipynb
│   └── Model training notebook
│
├── svm_model_tfidf.pkl
│   └── Trained SVM model
│
├── tfidf_vectorizer.pkl
│   └── TF-IDF transformer
│
├── emotion_mapping.pkl
│   └── Emotion label mapping
│
├── requirements.txt
│
└── README.md
```


---

# 🛠️ Technologies Used

## Programming Language

- Python


## Libraries

- Pandas
- NumPy
- Scikit-learn
- NLTK
- Emoji
- Streamlit


## Machine Learning Concepts

- Natural Language Processing
- Text Classification
- Feature Engineering
- TF-IDF Vectorization
- Support Vector Machine


---

# ⚙️ Installation

Clone this repository:

```bash
git clone https://github.com/yourusername/Emotion-Detection-NLP.git
```


Navigate to the project folder:

```bash
cd Emotion-Detection-NLP
```


Install dependencies:

```bash
pip install -r requirements.txt
```


---

# ▶️ Usage Example

Run:

```bash
streamlit run app.py
```


Example input:

```
I feel amazing and excited today
```


Example output:

```
Emotion: JOY
```


---

# ⚠️ Limitations

Although this project provides a complete NLP emotion classification pipeline, it has several limitations.


## 1. Context Understanding

Traditional machine learning models such as TF-IDF + SVM do not fully understand sentence context.

For example:

```
I am happy
```

and

```
I am not happy
```

contain similar words but have different meanings.


## 2. Sarcasm and Irony

The model may struggle with:

- Sarcastic expressions
- Ironical statements
- Complex emotional situations
- Negative expression


## 3. Dataset Limitation

The model performance depends on the training dataset.

The dataset may not represent:

- All writing styles
- Different domains
- Different cultures
- Real-world conversations


## 4. Subjective Emotion Labels

Emotion classification can be subjective because the same sentence may express different emotions depending on personal interpretation and context.


---

# 🚀 Future Improvements

Possible future improvements include:

- Implementing transformer-based models such as BERT or DistilBERT
- Using contextual word embeddings
- Training on larger and more diverse datasets
- Improving understanding of sarcasm and complex emotions
- Developing multimodal emotion recognition using text, audio, and images


---


Machine Learning | NLP | Data Science


---

# 🙏 Acknowledgement

This project was developed as part of my learning journey in Natural Language Processing and Machine Learning.

I followed the learning structure and project guidance provided by **Sheryians AI School**, which helped me understand the workflow of building an end-to-end Machine Learning project, including data preprocessing, model development, and deployment.

The implementation, experimentation, and modifications were carried out independently based on my understanding of the concepts.
