🎓 Student Performance Prediction using MLOps

📌 Project Overview

This project focuses on predicting student academic performance using Machine Learning and implementing MLOps practices to manage the machine learning lifecycle.

The project uses student demographic information, parental education, lunch type, test preparation, and academic scores to predict students' writing scores.

It demonstrates how machine learning models can be trained, evaluated, version-controlled, and tracked using MLOps tools.

🎯 Project Objectives

- Develop a Machine Learning model to predict student performance.
- Implement Git and GitHub for source code version control.
- Manage datasets using GitHub.
- Perform data preprocessing and feature engineering.
- Train models using different hyperparameter configurations.
- Implement model versioning.
- Track experiments and compare model performance using MLflow.
- Understand collaborative development using GitHub Pull Requests.

📊 Dataset Information

Dataset Name: Students Performance Dataset

File Name: StudentsPerformance.csv

Total Records: 1000

Total Features: 8

The dataset contains student information and academic scores.

Dataset Attributes

Feature| Description
gender| Gender of the student
race/ethnicity| Student's race/ethnicity group
parental level of education| Parent's education level
lunch| Type of lunch received
test preparation course| Test preparation course completion
math score| Mathematics examination score
reading score| Reading examination score
writing score| Writing examination score

Target Variable

Writing Score

The model predicts the student's writing score based on the remaining seven features.

🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Git
- GitHub
- MLflow
- Joblib


🤖 Machine Learning Algorithm

Random Forest Regressor

Random Forest Regression is used to predict students' writing scores using demographic information and other academic scores.

Different hyperparameter configurations will be tested to identify the best-performing model.

📈 MLOps Implementation

MLOps Component| Technology
Source Code Version Control| Git & GitHub
Dataset Management| GitHub
Data Preprocessing| Pandas & Scikit-learn
Model Training| Scikit-learn
Model Versioning| Joblib & Git Tags
Experiment Tracking| MLflow
Model Evaluation| Scikit-learn Metrics

📁 Project Structure

Student-Performance-MLOps/
│
├── dataset/
│   └── StudentsPerformance.csv
│
├── src/
│   ├── preprocessing.py
│   └── train.py
│
├── models/
│
├── experiments/
│
├── README.md
├── requirements.txt
└── .gitignore

📊 Model Evaluation Metrics

The trained models will be evaluated using:

- MAE: Mean Absolute Error.
- RMSE: Root Mean Squared Error.
- R² Score: Coefficient of Determination.

Different model versions will be compared based on their evaluation results.

🚀 Expected Outcomes

- Successful implementation of a machine learning pipeline.
- Version-controlled source code and dataset.
- Multiple trained model versions.
- Experiment tracking and model performance comparison.
- Practical understanding of MLOps workflows.
- Collaborative development using GitHub.

⚠️ Limitations

This project is developed for academic and educational purposes. The predictions are based on the supplied dataset and should not be used for real-world educational decisions.


Project Domain: Machine Learning Operations (MLOps)
