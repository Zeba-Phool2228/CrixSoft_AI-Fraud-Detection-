# 🛡️ AI Fraud Detection System

An AI-powered financial fraud detection system that uses **Machine Learning to identify potentially fraudulent transactions and estimate fraud risk in real time**.

The system combines a **Random Forest Classifier with SMOTE**, a **Flask REST API**, a **React-based security dashboard**, and a **SQLite audit database** to provide an end-to-end AI fraud detection prototype.

---

## 🎯 Internship Task

### AI for Fraud Detection

This project was developed as part of an **AI/ML internship task focused on AI for Fraud Detection**.

The objective is to develop a system capable of identifying unusual patterns in financial transactions and helping detect potentially fraudulent activities.

The project demonstrates the complete workflow:

```text
Transaction Data
       ↓
Data Preparation
       ↓
Machine Learning Model
       ↓
Fraud Prediction
       ↓
Fraud Probability
       ↓
Flask REST API
       ↓
React Security Dashboard
       ↓
Persistent Audit Logs
```

---

## ✨ Key Features

* 🤖 **AI-based fraud classification**
* 📊 **Fraud probability/risk scoring**
* 🌲 **Random Forest machine learning model**
* ⚖️ **SMOTE-based class imbalance handling**
* ⚡ **Real-time prediction through Flask REST API**
* 🖥️ **Interactive React security dashboard**
* 📋 **Persistent SQLite audit logs**
* 📈 **Fraud probability and risk visualizations**
* ⏱️ **Prediction latency monitoring**
* 🧪 **Model evaluation and verification**
* 🔐 **Security-conscious repository configuration**
* 📸 **Project screenshots and working demonstration**

---

## 🖥️ Application Overview

The application is organized into three main areas:

### 1. Security Command Dashboard

The dashboard provides an overview of fraud detection activity and model performance.

It displays:

* Transactions analyzed
* Fraud flagged
* Model fraud recall
* Last prediction latency
* Fraud probability timeline
* Risk distribution

The dashboard distinguishes **model evaluation metrics** from **runtime application statistics** so that model performance and live application activity are not confused.

---

### 2. Threat Analyzer

The Threat Analyzer is the primary interface for running an AI fraud prediction.

The application sends a transaction feature vector to the Flask backend.

The backend:

1. Receives the transaction data.
2. Processes the feature vector.
3. Runs the trained machine learning model.
4. Calculates the fraud probability.
5. Classifies the transaction.
6. Stores the prediction in the audit database.
7. Returns the result to the React frontend.

The result is displayed through an AI Assessment Report.

### Current Demo Workflow

The current prototype uses **verified sample transaction feature vectors** to demonstrate the complete machine learning inference pipeline.

The underlying dataset contains anonymized features such as:

```text
V1 – V28
```

These are machine-learning features rather than human-readable transaction fields. Therefore, the current prototype uses verified samples instead of expecting users to manually enter or understand anonymized feature values.

---

### 3. Audit Logs

The Audit Logs module provides a persistent history of analyzed transactions.

Each successful prediction can record information such as:

```text
Transaction ID
Timestamp
Transaction Amount
Fraud Probability
AI Decision
```

The records are stored in SQLite, allowing prediction history to remain available after refreshing the application.

---

# 🤖 Machine Learning

## Primary Model

The primary fraud detection model is a:

```text
Random Forest Classifier
```

with:

```text
SMOTE
```

used during training to address class imbalance.

Financial fraud datasets are typically highly imbalanced because legitimate transactions significantly outnumber fraudulent transactions.

SMOTE helps the training process better learn patterns associated with the minority fraud class.

---

## 🧠 Training Pipeline

```text
Raw Dataset
     ↓
Data Cleaning
     ↓
Data Preparation
     ↓
Feature Processing
     ↓
Train/Test Split
     ↓
SMOTE
     ↓
Random Forest Training
     ↓
Model Evaluation
     ↓
Final Model
```

The trained model artifacts are stored in:

```text
models/
```

---

# 📊 Dataset

The project uses the **Credit Card Fraud Detection dataset**, which contains anonymized transaction features.

The primary features include:

```text
Time
V1
V2
V3
V4
V5
V6
V7
V8
V9
V10
V11
V12
V13
V14
V15
V16
V17
V18
V19
V20
V21
V22
V23
V24
V25
V26
V27
V28
Amount
```

The target variable is:

```text
Class
```

where:

```text
0 = Legitimate
1 = Fraudulent
```

### Dataset Privacy and Repository Size

The original and cleaned datasets are intentionally excluded from the public repository because of their size and because they are not required for the deployed demonstration workflow.

The `.gitignore` configuration excludes:

```text
data/
```

The local SQLite runtime database is also excluded from version control.

---

# 📈 Model Performance

The project's verified model evaluation includes:

| Metric       |     Result |
| ------------ | ---------: |
| Accuracy     | **99.95%** |
| Fraud Recall |  **80.0%** |

These values are based on the project's model verification workflow.

### Important Distinction

The following are **model evaluation metrics**:

```text
Accuracy
Fraud Recall
```

While the following represent **runtime/application statistics**:

```text
Transactions Analyzed
Fraud Flagged
Last Prediction Latency
```

These measurements describe different aspects of the system and should not be interpreted as the same type of metric.

---

# 🏗️ System Architecture

```text
                  ┌─────────────────────────┐
                  │     React Frontend      │
                  │                         │
                  │  Security Dashboard     │
                  │  Threat Analyzer        │
                  │  Audit Logs             │
                  └────────────┬────────────┘
                               │
                               │ HTTP / JSON
                               ▼
                  ┌─────────────────────────┐
                  │      Flask Backend      │
                  │                         │
                  │  /api/health            │
                  │  /api/predict           │
                  │  /api/history           │
                  └────────────┬────────────┘
                               │
                 ┌─────────────┴─────────────┐
                 │                           │
                 ▼                           ▼
       ┌──────────────────┐        ┌──────────────────┐
       │ Random Forest    │        │ SQLite Database  │
       │ + SMOTE Model    │        │ Audit History    │
       └──────────────────┘        └──────────────────┘
```

---

# 🔌 REST API

The backend is implemented using **Flask**.

## Health Check

```http
GET /api/health
```

Used to verify that the backend is running and that the model is loaded.

Example response:

```json
{
  "status": "success",
  "message": "AI Fraud Detection API is running.",
  "model_loaded": true,
  "threshold": 0.5
}
```

> The threshold value returned by the API depends on the model configuration.

---

## Fraud Prediction

```http
POST /api/predict
```

Receives a transaction feature vector and performs AI inference.

Example response:

```json
{
  "status": "success",
  "prediction": 1,
  "label": "Fraudulent Transaction",
  "fraud_probability": 0.55,
  "record": {}
}
```

The prediction response includes:

* Prediction class
* Classification label
* Fraud probability
* Saved audit record

---

## Prediction History

```http
GET /api/history
```

Returns prediction records stored in the SQLite audit database.

---

# 🗄️ Database

The application uses **SQLite** for persistent prediction history.

The runtime database is:

```text
data/fraud_audit.db
```

Successful predictions are stored in the database and can subsequently be retrieved through the Audit Logs interface and:

```http
GET /api/history
```

The local database is excluded from version control through:

```text
data/
```

This prevents runtime prediction records from being unnecessarily committed to the public repository.

---

# 📁 Project Structure

```text
AI-Fraud-Detection/
│
├── data/
│   ├── creditcard.csv
│   ├── creditcard_clean.csv
│   └── fraud_audit.db
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   │
│   ├── package.json
│   ├── package-lock.json
│   └── vite.config.js
│
├── models/
│   ├── fraud_config.json
│   ├── fraud_random_forest_smote.joblib
│   └── fraud_scaler.joblib
│
├── src/
│   ├── app.py
│   ├── database.py
│   ├── predict.py
│   ├── prepare_data.py
│   ├── train_final_model.py
│   ├── verify_model.py
│   ├── random_forest.py
│   ├── smote_random_forest.py
│   ├── baseline_model.py
│   ├── weighted_logistic.py
│   ├── weighted_random_forest.py
│   ├── model_comparison.py
│   ├── threshold_analysis.py
│   ├── batch_inference_test.py
│   └── test_prediction.py
│
├── docs/
│   ├── screenshots/
│   │   ├── dashboard1.png
│   │   ├── dashboard2.png
│   │   ├── legitimate-prediction.png
│   │   ├── fraudulent-prediction.png
│   │   └── audit-logs.png
│   │
│   └── demo/
│       └── AI-Fraud-Detection-Demo.mp4
│
├── .gitignore
├── requirements.txt
└── README.md
```

> The `data/` directory shown above represents the expected local project structure. Dataset and runtime database files are intentionally excluded from the public Git repository.

---

# 🛠️ Technologies Used

## Programming Languages

* Python
* JavaScript
* HTML
* CSS

## Machine Learning

* Scikit-learn
* Random Forest
* SMOTE
* Pandas
* NumPy
* Joblib

## Backend

* Flask
* Flask-CORS
* REST API
* SQLite

## Frontend

* React
* Vite
* Recharts
* React Icons
* CSS

## Development Tools

* Visual Studio Code
* Git
* GitHub
* PowerShell

---

# ⚙️ Installation

## 1. Clone the Repository

```powershell
git clone https://github.com/Zeba-Phool2228/CrixSoft_AI-Fraud-Detection-.git
```

Navigate to the project:

```powershell
cd CrixSoft_AI-Fraud-Detection-
```

---

## 2. Create a Python Virtual Environment

On Windows PowerShell:

```powershell
python -m venv venv
```

Activate the environment:

```powershell
.\venv\Scripts\Activate.ps1
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then:

```powershell
.\venv\Scripts\Activate.ps1
```

---

## 3. Install Backend Dependencies

```powershell
pip install -r requirements.txt
```

---

# ▶️ Run the Backend

From the project root:

```powershell
python src\app.py
```

The Flask server runs locally at:

```text
http://127.0.0.1:5000
```

Available endpoints:

```text
GET  /api/health
POST /api/predict
GET  /api/history
```

---

# 🌐 Run the Frontend

Open another terminal.

Navigate to the frontend:

```powershell
cd frontend
```

Install dependencies:

```powershell
npm install
```

Start the Vite development server:

```powershell
npm run dev
```

Open the URL displayed by Vite, normally:

```text
http://localhost:5173/
```

---

# 🧪 Testing the System

The current prototype includes verified sample transactions for demonstrating the prediction workflow.

## Legitimate Transaction Test

1. Open the application.
2. Navigate to **Threat Analyzer**.
3. Load the verified legitimate sample.
4. Select:

```text
RUN AI ANALYSIS
```

5. Review the AI assessment result.

---

## Fraudulent Transaction Test

1. Open the application.
2. Navigate to **Threat Analyzer**.
3. Load the verified fraudulent sample.
4. Select:

```text
RUN AI ANALYSIS
```

5. Review the AI assessment result.

---

# 📋 Audit Log Verification

After performing predictions:

1. Open **Audit Logs**.
2. Verify that the new prediction appears.
3. Refresh the browser.
4. Verify that the record remains available.

This demonstrates that prediction history is persisted through the backend SQLite database rather than being maintained only in temporary frontend state.

---

# 🔐 Security Practices

Security was considered while preparing the project for public version control.

## Environment Files

Sensitive environment files are excluded:

```text
.env
.env.*
```

## Local Database and Dataset

Runtime data is excluded:

```text
data/
```

This prevents local datasets and runtime audit records from being unnecessarily committed to the public repository.

## Virtual Environments

Python virtual environments are excluded:

```text
venv/
.venv/
env/
```

## Frontend Generated Files

Generated frontend dependencies and build output are excluded:

```text
frontend/node_modules/
frontend/dist/
```

## Credentials

A source-code security check was performed for common credential-related terms, including:

```text
api_key
apikey
password
passwd
token
secret
private_key
```

No intentional credentials or private keys are included in the project source.

## Large Files

Large local datasets are intentionally excluded from the public repository to keep the repository manageable and avoid unnecessary exposure of local data.

---

# ⚠️ Current Scope and Limitations

This project is an **AI/ML fraud detection prototype developed for educational and internship purposes**, rather than a production banking security platform.

The current version:

* Uses anonymized transaction features.
* Uses a trained Random Forest model.
* Uses SMOTE during model training.
* Provides real-time inference through a local Flask API.
* Stores prediction history in SQLite.
* Provides an interactive React security dashboard.
* Does not connect directly to a banking or payment gateway.
* Does not automatically retrain itself from every new transaction.
* Does not currently provide CSV batch upload.
* Does not currently provide production-level authentication and authorization.

---

# 👤 Current User Workflow

The current prototype demonstrates the complete prediction pipeline using verified transaction samples.

```text
Open Application
       ↓
Threat Analyzer
       ↓
Load Verified Transaction Sample
       ↓
Run AI Analysis
       ↓
Flask REST API
       ↓
Random Forest Model
       ↓
Fraud Probability
       ↓
Legitimate / Fraudulent Result
       ↓
Audit Log Stored in SQLite
       ↓
Dashboard Updated
```

For a production-oriented application, transaction data would normally come from an upstream payment system, banking system, transaction processing service, or another trusted data source.

---

# 🔮 Future Improvements

## 📁 CSV Batch Upload

A future version could allow analysts to upload multiple transactions through a CSV file.

Possible workflow:

```text
CSV Upload
     ↓
Data Validation
     ↓
Feature Preprocessing
     ↓
AI Model
     ↓
Fraud Predictions
     ↓
Results Table
     ↓
Audit Logs
```

---

## 💳 Human-Friendly Transaction Input

The current dataset uses anonymized features such as `V1–V28`.

A future production-oriented interface could accept more understandable transaction information from a user or upstream system and transform it into the model's required feature representation.

---

## 📊 Advanced Analytics

Future versions could provide:

* Daily fraud trends
* Monthly fraud statistics
* Fraud rate monitoring
* Transaction volume analysis
* Interactive filtering
* Downloadable reports

---

## 🔐 Authentication

Future versions could introduce:

* User authentication
* Role-based access control
* Admin dashboard
* Secure API authentication

---

## 🗃️ Production Database

SQLite is suitable for the current prototype.

For larger deployments, a production database such as PostgreSQL could be introduced.

---

## ☁️ Cloud Deployment

Future versions could deploy:

* React frontend
* Flask API
* Production database
* Machine learning model

using cloud infrastructure.

---

## 🧠 Controlled Model Improvement

Future versions could introduce a controlled retraining pipeline where validated transaction data is periodically used to improve the fraud detection model.

---

# 📸 Screenshots

Project screenshots are available in:

```text
docs/screenshots/
```

The screenshots demonstrate:

* Security Command Dashboard
* Dashboard analytics
* Legitimate prediction
* Fraudulent prediction
* Persistent Audit Logs

---

# 🎥 Demo Video

A complete working demonstration is available in:

```text
docs/demo/AI-Fraud-Detection-Demo.mp4
```

The demonstration covers the main application workflow, including:

1. Starting the Flask backend
2. Opening the React frontend
3. Opening the Threat Analyzer
4. Loading a verified sample transaction
5. Running AI analysis
6. Viewing fraud probability
7. Viewing classification results
8. Checking dashboard statistics
9. Checking persistent audit logs

---

# 📋 Internship Requirement Alignment

The project addresses the **AI for Fraud Detection** internship requirement through the following implementation:

| Internship Requirement                | Project Implementation                                 |
| ------------------------------------- | ------------------------------------------------------ |
| AI-based fraud detection              | Random Forest Machine Learning model                   |
| Identify unusual transaction patterns | ML-based transaction classification                    |
| Analyze financial transaction data    | Credit card transaction dataset                        |
| Handle imbalanced fraud data          | SMOTE                                                  |
| Improve fraud detection               | Fraud-focused model training                           |
| Real-time analysis                    | Flask REST API                                         |
| Fraud risk estimation                 | Fraud probability score                                |
| User interface                        | React security dashboard                               |
| Prediction monitoring                 | Persistent SQLite audit logs                           |
| Model evaluation                      | Accuracy and fraud recall                              |
| Practical demonstration               | Working frontend and backend                           |
| Security awareness                    | `.gitignore`, credential checks, local-data protection |

---

# 🧪 Model Development Files

The repository contains multiple scripts supporting different stages of the machine learning workflow.

Examples include:

```text
prepare_data.py
random_forest.py
smote_random_forest.py
weighted_random_forest.py
weighted_logistic.py
model_comparison.py
threshold_analysis.py
train_final_model.py
verify_model.py
batch_inference_test.py
test_prediction.py
```

These scripts support:

* Data preparation
* Data cleaning
* Model training
* Model comparison
* Class imbalance handling
* Threshold analysis
* Final model training
* Prediction testing
* Model verification

---

# 📦 Saved Model Artifacts

The trained model artifacts are stored in:

```text
models/
```

Main files:

```text
fraud_random_forest_smote.joblib
fraud_scaler.joblib
fraud_config.json
```

The configuration file stores important model settings such as:

* Classification threshold
* Random state
* Test size
* Number of estimators
* SMOTE usage
* Feature columns
* Scaled columns

The trained model artifact is maintained separately from the dataset so that the application can perform inference without publishing the original transaction dataset.

---

# 🧭 Project Status

## Current Status

```text
✅ Data preparation
✅ Machine Learning model
✅ SMOTE imbalance handling
✅ Model evaluation
✅ Flask REST API
✅ React frontend
✅ Security dashboard
✅ Threat Analyzer
✅ Fraud probability
✅ Persistent SQLite audit logs
✅ Dashboard analytics
✅ Audit Log persistence
✅ Security checks
✅ Screenshots
✅ Demo video
✅ Git repository organization
✅ Professional documentation
```

## Planned / Future

```text
⏳ CSV batch upload
⏳ Human-friendly transaction input
⏳ User authentication
⏳ Production database
⏳ Cloud deployment
⏳ Advanced analytics
⏳ Controlled model retraining
```

---

# 🎓 Educational Purpose

This project demonstrates how Machine Learning can be integrated with modern web technologies to build an end-to-end fraud detection application.

It combines:

```text
Machine Learning
        +
Data Processing
        +
SMOTE
        +
Random Forest
        +
Flask REST API
        +
React
        +
SQLite
        +
Data Visualization
        +
Security Practices
```

into a single working prototype.

---

# 📜 License

This project was developed for **educational and internship purposes**.

---

# 🙌 Acknowledgements

Developed as part of an **AI/ML internship task focused on AI for Fraud Detection**.

The project demonstrates the practical application of Machine Learning for identifying potentially fraudulent financial transactions and integrating AI inference with a modern web-based monitoring interface.
