# Student Performance Prediction using MLOps

A reproducible machine-learning project that predicts a student's writing score from the other seven columns in the Students Performance dataset. It includes preprocessing, multiple Random Forest experiments, evaluation, model artifact versioning, and experiment tracking with MLflow.
Academic-use notice: This model is for learning and demonstration only. It must not be used to grade, rank, admit, discipline, or make other consequential decisions about students.


## 1. Project objectives
- Build a regression model to predict writing scores.
- Preprocess categorical and numerical features in a reproducible pipeline.
- Compare multiple Random Forest hyperparameter configurations.
- Evaluate models using MAE, RMSE, and R².
- Track parameters, metrics, and model artifacts with MLflow.
- Save the best fitted pipeline with Joblib.
- Use Git/GitHub commits, branches, tags, and pull requests to demonstrate version control.

## 2. Dataset
File: data/StudentsPerformance.csv
Records: 1,000
Columns: 8
Column	Description	Type
gender	Student gender	Categorical
race/ethnicity	Student group	Categorical
parental level of education	Parent's education level	Categorical
lunch	Lunch type	Categorical
test preparation course	Test preparation status	Categorical
math score	Mathematics score	Numeric
reading score	Reading score	Numeric
writing score	Writing score	Numeric target
Target: writing score
Input features: the other seven columns.

The training script uses a 80/20 train/test split with a fixed random seed. Categorical columns are one-hot encoded and numerical columns are passed through. Preprocessing is fitted only on the training data through an sklearn Pipeline, reducing the risk of data leakage.

## 3. Technology stack
- Python 3.10+
- pandas and NumPy
- scikit-learn
- MLflow
- Joblib
- Git and GitHub

## 4. Project Structure

The project is organized into the following directory structure:

```text
student-performance-mlops/
│
├── data/
│   └── StudentsPerformance.csv
│
├── models/
│   └── Generated model and metrics
│
├── mlruns/
│   └── MLflow tracking data (generated)
│
├── src/
│   ├── train.py
│   └── predict.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Installation and Setup

Follow these steps to set up the project locally.

**Step 1: Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**Step 2: Navigate to the project directory**

```bash
cd student-performance-mlops
```

**Step 3: Create a virtual environment**

For Windows:

```bash
python -m venv .venv
```

**Step 4: Activate the virtual environment**

```bash
.venv\Scripts\activate
```

**Step 5: Install the required dependencies**

```bash
python -m pip install -r requirements.txt
```

## 6. Model Training and Experiment Tracking

Run the following command to train the machine learning model:

```bash
python src/train.py
```

The training script performs the following operations:

- Loads and preprocesses the student performance dataset.
- Trains three Random Forest Regressor configurations.
- Evaluates each model using MAE, RMSE and R² Score.
- Logs hyperparameters, evaluation metrics and model artifacts using MLflow.
- Identifies the best-performing configuration based on the lowest MAE.
- Saves the best trained pipeline using Joblib.

**View experiments using MLflow:**

Start the MLflow dashboard in a separate terminal:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open the following URL in your browser:

```text
http://127.0.0.1:5000
```

Select the `Student-Writing-Score-Prediction` experiment to compare model configurations and performance metrics.

## 7. View experiments in MLflow
After training, run:
mlflow ui
Open the URL printed in the terminal (normally http://127.0.0.1:5000). Select the Student-Writing-Score-Prediction experiment to compare runs, parameters, metrics, and artifacts.

Keep the training terminal running while viewing the UI. Stop the UI with Ctrl+C.

## 8. Make a prediction
After a successful training run:
python src/predict.py
The script asks for the seven input features and prints the predicted writing score. Enter categories exactly as shown in the dataset, for example female, group B, bachelor's degree, standard, and completed.

You can also run the predictor with values as command-line arguments:
python src/predict.py --gender female --race "group B" --parental "bachelor's degree" --lunch standard --prep completed --math 78 --reading 82

## 9. MLOps workflow demonstrated
MLOps activity	Implementation
Source-code version control	Git and GitHub
Dataset tracking	Dataset committed to GitHub (subject to repository size and data-use terms)
Data preprocessing	scikit-learn ColumnTransformer and Pipeline
Model training	Random Forest Regressor
Experiment tracking	MLflow parameters, metrics, and artifacts
Model artifact versioning	Joblib model file and Git tags
Model evaluation	MAE, RMSE, and R²
Collaboration	Git branches, commits, and pull requests
Suggested Git workflow
git init
git add .
git commit -m "Initial student performance prediction pipeline"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
After a model change and successful evaluation, commit the code and tag the corresponding model version:
git add src/
git commit -m "Compare Random Forest hyperparameters"
git tag -a v1.0 -m "First evaluated student performance model"
git push origin main --tags
A Git tag identifies the source-code state associated with a model version. Keep the model file and its best_metrics.json together for reproducibility. For a larger production system, use an artifact store or MLflow Model Registry rather than committing large model binaries to Git.

## 10. Limitations and responsible use
- The dataset contains only 1,000 records and may not represent other schools, regions, or student populations.
- Predictions are estimates, not guaranteed scores.
- The dataset includes demographic attributes. Their inclusion can encode historical or social differences; evaluate fairness and consider excluding sensitive or inappropriate features before any real-world use.
- The model is not validated for real educational decisions.
- Test-set metrics estimate performance on a held-out sample from this dataset; they do not establish generalization to a different population.

## 11. Expected outcome
Running the pipeline produces several tracked Random Forest experiments, a selected model, evaluation metrics, and a prediction interface. Actual metric values are generated by running the code in your Python environment; they are intentionally not pre-filled in this README.
