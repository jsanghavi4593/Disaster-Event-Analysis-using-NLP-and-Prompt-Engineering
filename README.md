# Disaster Event Analysis using NLP and Prompt Engineering

## Project Overview

This project explores the application of Natural Language Processing (NLP), machine learning, and prompt engineering concepts to analyze disaster-related social media posts.

Using Twitter data, the project develops an NLP pipeline to preprocess textual information, identify semantic relationships between disaster-related terms, classify sentiment, and extract structured information such as disaster type, location, and emergency requirements.

The implementation combines traditional NLP techniques, Word2Vec embeddings, sentiment classification, and structured information extraction to demonstrate how unstructured social media content can be transformed into meaningful insights for disaster analysis and emergency response.

## Project Objectives

- Perform exploratory data analysis on disaster-related social media posts.
- Apply text preprocessing techniques to clean and normalize textual data.
- Generate semantic word representations using Word2Vec.
- Analyze relationships between disaster-related terms.
- Classify tweets into Positive, Negative, and Neutral sentiment categories.
- Implement TF-IDF-based text representation and Logistic Regression classification.
- Explore Zero-shot and Few-shot prompt engineering approaches.
- Extract disaster types, geographical locations, and emergency requirements from social media posts.

## Dataset Description

**Dataset:** Disasters on Social Media (Figure Eight / CrowdFlower)

**File:** `socialmedia-disaster-tweets-DFE.csv`

**Source:** Twitter

| Dataset Attribute | Details |
|---|---|
| Total Records | 10,876 |
| Total Features | 13 |
| Text Column | `text` |
| Target Column | `choose_one` |
| Additional Features | `keyword`, `location`, `tweetid`, `userid` |
| Classification Labels | Relevant / Not Relevant |

The dataset contains manually annotated disaster-related and non-disaster-related tweets. The tweet text serves as the primary input for NLP processing, while the `choose_one` column provides the relevance classification.

**Dataset Source:** [Disasters on Social Media – Kaggle](https://www.kaggle.com/datasets/jannesklaas/disasters-on-social-media)

## Methodology and Implementation

### 1. Exploratory Data Analysis

Performed initial dataset exploration to understand the structure and characteristics of the social media data.

Key activities:
- Dataset dimensions and feature inspection.
- Missing-value and duplicate-record analysis.
- Target-class distribution.
- Unique keyword analysis.
- Vocabulary size estimation.
- Sample tweet examination.
- Identification of frequently occurring words.

### 2. Text Preprocessing

Applied NLP preprocessing techniques using NLTK to transform raw tweets into clean textual representations.

Techniques implemented:
- Lowercase conversion.
- URL removal.
- Twitter mention removal.
- Special character and punctuation removal.
- Word tokenization.
- English stop-word removal.
- Word lemmatization.
- Part-of-Speech (POS) tagging.
- Word-frequency analysis.

### 3. Word Embedding Analysis – Word2Vec

Implemented the Word2Vec Skip-Gram architecture using Gensim to learn semantic representations of disaster-related terms.

**Model Configuration:**

| Parameter | Value |
|---|---|
| Architecture | Skip-Gram |
| Vector Size | 100 |
| Window Size | 5 |
| Minimum Word Count | 2 |
| Training Epochs | 10 |
| Random Seed | 42 |

Key activities:
- Training Word2Vec on preprocessed tweets.
- Generating 100-dimensional word embeddings.
- Identifying disaster-related terms.
- Finding the top five semantically similar words.
- Examining individual word embedding vectors.

### 4. Sentiment Analysis and Classification

Applied VADER sentiment analysis to categorize disaster-related tweets into three sentiment classes:

- Positive
- Negative
- Neutral

The generated sentiment labels were used as target variables for supervised machine learning classification.

**Machine Learning Pipeline:**

1. VADER sentiment scoring using compound scores.
2. 80:20 training and testing split.
3. TF-IDF feature extraction with a maximum of 5,000 features.
4. Logistic Regression model training.
5. Sentiment prediction on test data.

**Model Evaluation:**

The classifier achieved the following results:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 77.2% |
| Weighted Precision | 77.2% |
| Weighted Recall | 77.2% |
| Weighted F1-Score | 76.8% |

Additional evaluation included a classification report and confusion matrix.

### 5. Prompt Engineering and Information Extraction

Explored two prompting strategies for extracting structured information from disaster-related tweets.

**Zero-shot Prompting**
- Uses task instructions without providing examples.
- Focuses on extracting disaster-related information directly from tweet content.

**Few-shot Prompting**
- Uses example-based instructions to demonstrate the expected output format.
- Aims to improve the consistency and structure of extracted information.

**Information Extraction Fields:**
- Disaster Type
- Location
- Emergency Requirement

The notebook demonstrates these concepts using rule-based keyword matching and NLTK Named Entity Recognition (NER) for geographical entity identification.

*Implementation Note: The prompting comparison is simulated using rule-based information extraction rather than a live Large Language Model (LLM) API.*

## Technologies and Libraries

| Technology / Library | Application |
|---|---|
| Python | Core programming language |
| Jupyter Notebook | Development and experimentation |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| NLTK | Text preprocessing and linguistic analysis |
| Gensim | Word2Vec Skip-Gram embeddings |
| Scikit-learn | Machine learning and model evaluation |
| VADER | Sentiment analysis |
| TF-IDF | Text feature extraction |
| Logistic Regression | Sentiment classification |
| Named Entity Recognition | Geographical information extraction |

## Project Structure

```text
Disaster-Event-Analysis-using-NLP-and-Prompt-Engineering/
│
├── socialmedia-disaster-tweets-DFE.csv
├── Disaster Event Analysis using NLP and Prompt Engineering.ipynb
└── README.md
```

## Key Findings

- Successfully processed disaster-related social media text using NLP preprocessing techniques.
- Generated 100-dimensional word embeddings using Word2Vec Skip-Gram.
- Identified semantic relationships between disaster-related words.
- Developed a three-class sentiment classification model achieving 77.2% accuracy.
- Demonstrated structured disaster information extraction using Zero-shot and Few-shot prompting concepts.
- Combined traditional NLP techniques and machine learning approaches into an integrated text analysis workflow.

## Conclusion

This project demonstrates the practical application of NLP and machine learning techniques for disaster-related social media analysis. By integrating text preprocessing, semantic word embeddings, sentiment classification, and structured information extraction, the implementation illustrates how unstructured social media content can be transformed into useful information for understanding disaster-related communication.

The project also highlights the potential of combining traditional NLP methodologies with prompt engineering concepts to support future developments in disaster monitoring and emergency information systems.

## References and Resources

- [Disasters on Social Media Dataset – Kaggle](https://www.kaggle.com/datasets/jannesklaas/disasters-on-social-media)
- [NLTK Documentation](https://www.nltk.org/)
- [Gensim Documentation](https://radimrehurek.com/gensim/)
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/)
