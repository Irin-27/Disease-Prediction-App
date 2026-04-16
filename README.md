# 🏥 Diabetes Prediction App — Project 1

**An end-to-end Machine Learning web app** that predicts diabetes risk
from clinical health metrics using Logistic Regression and Random Forest.

---

## 🗂 Project Structure

```
diabetes_app/
├── train_model.py        # EDA + model training + saves .pkl files
├── app.py                # Streamlit web app (loads .pkl, shows UI)
├── requirements.txt      # Python dependencies
├── diabetes.csv          # Dataset (download from Kaggle — see below)
├── model.pkl             # Generated after running train_model.py
├── scaler.pkl            # Generated after running train_model.py
└── model_metadata.pkl    # Generated after running train_model.py
```

---

## ⚙️ Setup — Local

### 1. Get the dataset
1. Go to https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database
2. Download `diabetes.csv`
3. Place it in this folder (same level as `train_model.py`)

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train_model.py
```
This generates `model.pkl`, `scaler.pkl`, `model_metadata.pkl`.

### 4. Run the app
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`

---

## 🚀 Deployment

### Option A — Hugging Face Spaces (Recommended for beginners)

1. Create a free account at https://huggingface.co
2. New Space → SDK: **Streamlit** → give it a name
3. Upload all files including the 3 `.pkl` files
4. HF Spaces auto-detects `requirements.txt` and installs dependencies
5. Your app is live at `https://huggingface.co/spaces/YOUR_NAME/YOUR_SPACE`

### Option B — Render

1. Push code to a GitHub repo (include the `.pkl` files)
2. Go to https://render.com → New → Web Service → connect repo
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
5. Deploy!

---

## 🧠 Interview Talking Points

| Topic | What to say |
|-------|------------|
| **Algorithm** | "I trained Logistic Regression (sigmoid-based linear model) and Random Forest (ensemble of decision trees) and selected the best by ROC-AUC." |
| **EDA** | "I found that 5 columns used 0 as a placeholder for missing values (biologically impossible), so I replaced them with the column median." |
| **Feature Scaling** | "StandardScaler transforms features to mean=0, std=1. Essential for Logistic Regression since it's sensitive to feature magnitude." |
| **Model Selection** | "I used ROC-AUC over accuracy because the dataset is imbalanced — 65% non-diabetic. A dummy classifier that always says 'No' gets 65% accuracy but poor AUC." |
| **Deployment** | "I serialized the trained model with pickle, committed it to the repo, and Streamlit loads it at startup — users get instant predictions without retraining." |
| **Stack** | "Python for ML, scikit-learn for algorithms, Streamlit for the web UI, deployed on Hugging Face Spaces." |

---

## 📊 Expected Results

```
Model               Accuracy    ROC-AUC
Logistic Regression   ~77%       ~0.84
Random Forest         ~79%       ~0.85
```

---

## ⚠️ Disclaimer
For educational portfolio purposes only. Not a medical device or diagnostic tool.
