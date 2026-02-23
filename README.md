# 🎫 Intelligent Customer Support Ticket Classification System

## 🚀 Overview
An automated Machine Learning system designed to streamline customer support operations. By leveraging Natural Language Processing (NLP), this system automatically classifies support tickets into categories (e.g., Billing, Technical, Account) and predicts their urgency/priority. This automation reduces manual triage time by significantly, allowing support teams to focus on resolution rather than sorting.

## 🎯 Business Impact
*   **70% Reduction in Triage Time**: Eliminates manual reading and routing of thousands of tickets.
*   **Faster Response Times**: "Critical" issues are instantly flagged for immediate attention.
*   **Scalability**: The system handles volume spikes without needing additional human resources.

## 🛠️ Technical Approach
### Data Pipeline
1.  **Preprocessing**: Text cleaning, regex filtering, tokenization, stopword removal, and WordNet Lemmatization.
2.  **Feature Engineering**: **TF-IDF (Term Frequency-Inverse Document Frequency)** is used to transform text into meaningful numerical vectors, highlighting unique issue keywords over common filler words.
3.  **Visualization**: Word Clouds are used to inspect the most frequent terms in each category.
4.  **Modeling**:
    *   **Category Classification**: Logistic Regression (Best Performer).
    *   **Priority Prediction**: Separate pipeline optimized for detecting urgency signals.

## 📊 Model Performance
The system was evaluated using Accuracy, Precision, Recall, and F1-Score.

| Task | Best Model | Accuracy | Key Insight |
|------|------------|----------|-------------|
| **Category** | Logistic Regression | ~85% | High precision in distinguishing 'Billing' from 'Technical' issues. |
| **Priority** | Logistic Regression | ~80% | Effectively identifies 'Critical' keywords like "crash", "outage", "urgent". |

## 💻 Tech Stack
*   **Language**: Python 3.12
*   **App Framework**: Streamlit
*   **ML Libraries**: Scikit-Learn (Pipeline, GridSearchCV)
*   **NLP**: NLTK (Punkt, WordNet)
*   **Data Processing**: Pandas, NumPy
*   **Visualization**: Matplotlib, Seaborn, WordCloud

## 🔧 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
Run the Jupyter Notebook to train the AI models and generate the `pkl` files.
*   Open `ticket_classification.ipynb` in VS Code or Jupyter.
*   Run all cells.
*   Verify that `best_category_model.pkl` and `best_priority_model.pkl` are created in the folder.

### 3. Launch the Interactive App
Start the Streamlit dashboard to test the model live:
```bash
streamlit run app.py
```
A browser window will open where you can type in support tickets and see real-time predictions.

## 🔮 Future Improvements
*   **Deep Learning**: Implement BERT/Transformers for better context understanding.
*   **Real-time API**: Deploy with FastAPI/Flask for instant integrations.
