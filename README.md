# 🎓 Placement Prediction Model

## 📌 Project Overview
The Placement Prediction Model is a Machine Learning web application designed to predict whether a student is likely to get placed based on academic performance, skills, certifications, internships, and completed projects.

The project also uses **SHAP (SHapley Additive exPlanations)** to help explain the factors influencing the model's predictions.

## 🚀 Features
- Student placement prediction using Machine Learning.
- Logistic Regression classification model.
- Data preprocessing and feature scaling using StandardScaler.
- SHAP-based model explainability.
- Flask-based web application.
- User-friendly interface for entering student details.

## 🛠️ Technologies Used
- Python
- Flask
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- SHAP
- HTML and CSS

## 📊 Model Inputs
- IQ
- Previous Semester Result
- CGPA
- Certification Courses
- Internship Experience
- Communication Skills
- Projects Completed

## 📁 Project Structure
```text
Placement-Prediction-Model/
│
├── static/
├── templates/
├── app.py
├── model.pkl
├── requirements.txt
├── placement prediction model training.ipynb
└── README.md
```

## ⚙️ Installation and Setup

1. Clone the repository:
```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:
```bash
cd Placement-Prediction-Model
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the Flask application:
```bash
python app.py
```

5. Open the local URL displayed in your terminal in your browser.

## 🔍 Explainability with SHAP
SHAP is used to understand how different input features contribute to the model's predictions, making the results more interpretable.

## 👩‍💻 Author
**Rupali Pal**

MCA | Machine Learning & Artificial Intelligence Enthusiast
