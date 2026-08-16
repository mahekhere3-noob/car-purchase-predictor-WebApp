# Car Purchase Predictor Web App 🚗

A **Decision Tree Classifier** that predicts whether a customer is likely to purchase a car, based on their demographic and financial profile. Built with `pandas` and `scikit-learn`, with an interactive **Streamlit web interface**.

---

## 📊 Problem Statement

Can a customer's basic profile predict whether they'll buy a car?

This project trains a Decision Tree on customer records — age, gender, annual income, marital status, driving license status, and home ownership — to classify new customers as likely buyers or not.

---

## 📁 Dataset

- **20** customer records (small, illustrative dataset)
- **Features:** Age, Gender, Annual Income, Marital Status, Has Driving License, Owns House
- **Target:** Buy Car (Yes / No)

---

## ⚙️ Approach

1. Load customer data into a pandas DataFrame
2. Encode categorical features using `LabelEncoder`
3. Split into training and test sets (80/20)
4. Fit a `DecisionTreeClassifier` on the training set
5. Evaluate using accuracy, a confusion matrix, and a classification report
6. Predict purchase likelihood for a new customer

---

## 🧠 Tech Stack

**Model:**
- Python 3
- pandas
- scikit-learn

**Web Interface:**
- Streamlit

---

## 🚀 How to Run

### Option 1 — Run the script
```bash
git clone <your-repo-url>
cd car-purchase-predictor
pip install pandas scikit-learn matplotlib
python car-purchase.py
```

### Option 2 — Run the web app
```bash
pip install streamlit pandas scikit-learn
streamlit run app.py
```
This opens an interactive dashboard where you can enter a customer's profile and get an instant purchase-likelihood result with a confidence score.

---

## 📈 Result

The model achieves **75% accuracy** on the test set. For a sample customer (age 33, male, ₹7,00,000 income, married, has license, owns house), it predicts **Likely to Buy** with 100% confidence.

---

## 🔍 Limitations & Next Steps

- Extremely small dataset (20 rows) — not representative of real buying behavior.
- Decision Trees can overfit easily on small data; this one wasn't depth-constrained.
- No cross-validation was used to confirm results are stable.

**Planned improvements:**
- Use a larger, real-world dataset
- Add `max_depth` tuning to reduce overfitting risk
- Compare against other classifiers (Random Forest, Logistic Regression)

---

## 📝 Note

This project was built as a learning exercise in classification and decision trees using scikit-learn.
