# Heart Disease Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-orange)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-yellow)
![Domain](https://img.shields.io/badge/Domain-Healthcare-red)
![Accuracy](https://img.shields.io/badge/Retrospective%20Test%20Accuracy-91.67%25-brightgreen)
![Jupyter](https://img.shields.io/badge/Notebook-Jupyter-orange)

## Project Overview

This project focuses on predicting the presence of heart disease using machine learning algorithms and patient clinical data.

The project implements an end-to-end machine learning pipeline involving data preprocessing, exploratory data analysis, feature engineering, classification, hyperparameter tuning, ensemble learning, nested cross-validation, threshold optimization, and model explainability.

Twelve advanced classification models were evaluated to identify a suitable predictive model. The optimized Support Vector Machine (SVM) achieved a retrospective test accuracy of **91.67%**, recall of **100%**, and ROC-AUC of **0.9656**.

The project also provides healthcare recommendations and demonstrates the potential application of machine learning in clinical decision support.

## Problem Statement

Cardiovascular diseases are a major global healthcare concern. Early identification and appropriate management of patients with potential heart disease can support timely medical intervention.

The objective of this project is to develop a machine learning classification framework that identifies the presence of heart disease using patient demographic and clinical attributes.

## Project Objectives

- Perform comprehensive exploratory data analysis on patient clinical records.
- Identify features associated with heart disease.
- Build and evaluate multiple machine learning classification models.
- Optimize model performance through hyperparameter tuning.
- Explore advanced ensemble learning techniques.
- Apply nested cross-validation to assess model generalization.
- Optimize classification thresholds.
- Analyze feature importance and subgroup performance.
- Develop a reusable patient prediction function.
- Save the trained model and preprocessing pipeline.
- Provide recommendations for hospital healthcare departments.

## Dataset

**Project ID:** PRCP-1016

**Domain:** Healthcare

**Total patient records:** 180

**Input features:** 13

**Target variable:** `heart_disease_present`

**Problem type:** Supervised Binary Classification

### Dataset Files

| Dataset | Dimensions | Description |
|---|---|---|
| values.csv | 180 × 14 | Patient identifiers and clinical features |
| labels.csv | 180 × 2 | Patient identifiers and disease labels |
| Merged dataset | 180 × 14 | 13 predictors and one target after identifier removal |

The datasets were merged using the unique `patient_id` column. The identifier was subsequently removed because it does not provide meaningful clinical information for prediction.

[Download Project Dataset](https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1016-HeartDieseasePred.zip)

### Dataset Attributes

| Feature | Description |
|---|---|
| age | Patient age in years |
| sex | Patient sex (0: Female, 1: Male) |
| chest_pain_type | Chest pain category |
| resting_blood_pressure | Resting blood pressure |
| serum_cholesterol_mg_per_dl | Serum cholesterol level |
| fasting_blood_sugar_gt_120_mg_per_dl | Whether fasting blood sugar exceeds 120 mg/dL |
| resting_ekg_results | Resting electrocardiogram results |
| max_heart_rate_achieved | Maximum heart rate achieved |
| exercise_induced_angina | Presence of exercise-induced chest pain |
| oldpeak_eq_st_depression | Exercise-induced ST depression |
| slope_of_peak_exercise_st_segment | Slope of peak exercise ST segment |
| num_major_vessels | Number of major vessels identified through fluoroscopy |
| thal | Thallium stress test result |

### Target Variable

| Class | Description | Records | Percentage |
|---|---|---:|---:|
| 0 | Heart Disease Absent | 100 | 55.56% |
| 1 | Heart Disease Present | 80 | 44.44% |

The dataset has a modest class imbalance. No oversampling or undersampling techniques were applied.

## Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Gradient Boosting | XGBoost, CatBoost |
| Hyperparameter Tuning | GridSearchCV |
| Model Validation | Stratified K-Fold, Nested Cross-Validation |
| Model Explainability | Permutation Importance |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook, Google Colab |

## Project Workflow

**Data Collection → Data Merging → Data Cleaning → Exploratory Data Analysis → Feature Engineering → Model Building → Hyperparameter Tuning → Advanced Model Optimization → Model Evaluation → Explainability → Patient Prediction → Model Serialization**

### 1. Data Collection and Preprocessing

- Imported patient feature and label datasets.
- Validated patient identifiers before merging.
- Inspected dataset dimensions and data types.
- Checked missing values and duplicate records.
- Validated categorical feature values.
- Removed the non-predictive patient identifier.
- Identified potential outliers using the Interquartile Range (IQR) method.
- Retained valid extreme clinical measurements.
- Separated input features and the target variable.

### 2. Exploratory Data Analysis

Performed comprehensive statistical and visual analysis to understand patient characteristics and their associations with heart disease.

The analysis included:

- Target class distribution.
- Age and sex distribution.
- Numerical feature distributions.
- Cholesterol and blood pressure analysis.
- Chest pain category analysis.
- Maximum heart rate analysis.
- Exercise-induced angina analysis.
- Thallium stress test analysis.
- Correlation heatmaps.
- Boxplots and outlier detection.
- Disease prevalence across demographic groups within the sample.

Feature relationship analysis was performed using training records to reduce test-data leakage.

### 3. Feature Engineering and Preprocessing

The following techniques were implemented and evaluated:

- One-Hot Encoding for categorical variables.
- StandardScaler for numerical feature standardization.
- RobustScaler for reducing sensitivity to extreme values.
- Feature selection during advanced optimization.
- ColumnTransformer for feature-specific preprocessing.
- Scikit-learn Pipeline for integrating preprocessing and model training.

Preprocessing transformations were fitted within training folds to prevent information leakage.

### 4. Train-Test Split

The dataset was divided using an 80:20 stratified train-test split.

| Dataset | Records | Disease Absent | Disease Present |
|---|---:|---:|---:|
| Training | 144 | 80 | 64 |
| Testing | 36 | 20 | 16 |
| Total | 180 | 100 | 80 |

**Random State:** 42

Stratified splitting preserved the original class distribution in both subsets.

### 5. Machine Learning Models

The initial experimentation included a Dummy Classifier baseline and multiple supervised classification algorithms.

Advanced experimentation evaluated the following twelve models.

**Individual Classification Models**

1. Logistic Regression
2. K-Nearest Neighbors (KNN)
3. Support Vector Machine (SVM)
4. Decision Tree
5. Random Forest
6. Gaussian Naive Bayes
7. XGBoost
8. Extra Trees
9. Linear Discriminant Analysis (LDA)
10. CatBoost

**Ensemble Learning Models**

11. Soft Voting Classifier
12. Stacking Classifier

### 6. Hyperparameter Tuning

GridSearchCV was used to evaluate different model configurations.

The optimization process explored:

- Regularization parameters.
- SVM kernel parameters.
- Number of nearest neighbors.
- Tree depth and estimator configurations.
- Scaling techniques.
- Feature selection.
- Ensemble learning configurations.

### 7. Nested Cross-Validation

Nested cross-validation was implemented to improve the reliability of model comparison.

| Validation Component | Configuration |
|---|---|
| Outer Cross-Validation | 5-fold Stratified K-Fold |
| Inner Cross-Validation | 4-fold Stratified K-Fold |
| Model Selection Metric | Accuracy |
| Hyperparameter Optimization | GridSearchCV |
| Random State | 42 |

The inner folds were used for hyperparameter selection, while the outer folds were used to estimate candidate model performance.

## Model Evaluation Metrics

The following evaluation metrics were used:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- F1-Score
- ROC-AUC
- Log Loss
- Brier Score
- Confusion Matrix
- Precision-Recall Curve
- Training-validation accuracy gap

Recall was considered particularly relevant because false-negative predictions may have significant consequences in healthcare applications.

## Advanced Model Performance Comparison

| Model | Nested CV Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **SVM** | **83.35%** | 91.66% | 71.79% | 78.70% | 0.8809 |
| Extra Trees | 82.68% | 85.67% | 75.00% | 79.50% | 0.8710 |
| KNN | 82.64% | 82.93% | 78.21% | 79.87% | 0.8568 |
| Stacking | 81.97% | 90.12% | 70.26% | 77.30% | 0.8684 |
| XGBoost | 81.95% | 82.01% | 76.67% | 78.96% | 0.8622 |
| Naive Bayes | 80.59% | 80.69% | 76.54% | 78.00% | 0.8525 |
| Random Forest | 80.57% | 81.74% | 74.87% | 77.33% | 0.8826 |
| CatBoost | 80.57% | 81.91% | 73.46% | 76.84% | 0.8748 |
| LDA | 79.21% | 81.25% | 71.92% | 75.23% | 0.8752 |
| Soft Voting | 79.21% | 82.70% | 71.92% | 75.25% | 0.8704 |
| Logistic Regression | 78.50% | 81.67% | 70.26% | 74.21% | 0.8626 |
| Decision Tree | 72.91% | 70.30% | 68.72% | 69.01% | 0.7856 |

Support Vector Machine achieved the highest nested cross-validation accuracy and was selected as the final academic model.

The nested cross-validation metrics use the estimators' default prediction decisions rather than the subsequently optimized probability threshold.

## Final Selected Model

**Support Vector Machine (SVM) with RBF Kernel**

### Model Configuration

| Parameter | Selected Value |
|---|---|
| Algorithm | Support Vector Machine |
| Kernel | RBF |
| C | 1 |
| Gamma | 0.01 |
| Scaler | StandardScaler |
| Feature Selection | All input features retained |
| Classification Threshold | 0.45 |
| Nested CV Accuracy | 83.35% |
| Training Accuracy (mean across outer folds) | 86.98% |
| Training-Validation Accuracy Gap | 3.63 percentage points |

The SVM model demonstrated the highest nested validation accuracy among the evaluated candidates, with a relatively small training-validation performance gap.

## Classification Threshold Optimization

The classification threshold was optimized using training out-of-fold predicted probabilities.

Instead of relying exclusively on the default probability threshold of 0.50, multiple thresholds were evaluated to identify a suitable balance between classification accuracy and disease detection.

**Selected threshold:** 0.45

### Threshold Optimization Results

| Metric | Training OOF Result |
|---|---:|
| Accuracy | 83.33% |
| Precision | 81.25% |
| Recall | 81.25% |
| Specificity | 85.00% |
| F1-Score | 81.25% |

The optimized threshold was selected using training predictions rather than test-set performance.

The threshold is an experimental classification setting and has not been clinically validated.

## Final Model Performance

### Initial XGBoost vs. Advanced SVM

| Metric | Initial XGBoost | Advanced SVM |
|---|---:|---:|
| Retrospective Test Accuracy | 80.56% | **91.67%** |
| Precision | 69.57% | **84.21%** |
| Recall | 100% | **100%** |
| Specificity | 65.00% | **85.00%** |
| F1-Score | 82.05% | **91.43%** |
| ROC-AUC | 0.9469 | **0.9656** |
| Log Loss | 0.3417 | **0.3043** |
| Brier Score | 0.0992 | **0.0905** |
| False Positives | 7 | **3** |
| False Negatives | 0 | **0** |

### Performance Improvements

- Retrospective test accuracy increased by **11.11 percentage points**.
- Precision increased from 69.57% to 84.21%.
- Specificity increased from 65% to 85%.
- False-positive predictions decreased from seven to three.
- All 16 positive test records were correctly identified by both models.

These results represent retrospective comparisons on the same previously inspected test set and should not be interpreted as independent clinical validation.

The optimized SVM and its default probability threshold produced identical classifications on this test set.

## Confusion Matrix

| Actual / Predicted | Disease Absent | Disease Present |
|---|---:|---:|
| Disease Absent | 17 (TN) | 3 (FP) |
| Disease Present | 0 (FN) | 16 (TP) |

The final model correctly classified 33 out of 36 test records.

## Key Insights from Exploratory Data Analysis

- The dataset contains 180 patients with 13 clinical predictors.
- No missing values or duplicate medical records were identified.
- The dataset contains 100 negative and 80 positive disease labels.
- Cholesterol and exercise-induced ST depression exhibited right-skewed distributions.
- Patients with positive disease labels had lower average maximum heart rates within the training sample.
- Higher ST depression and major vessel counts were associated with positive disease labels.
- Exercise-induced angina, chest pain type, and major vessel count showed notable associations with the target.
- Male patients were more heavily represented than female patients in the supplied dataset.
- Valid extreme clinical measurements were retained instead of being automatically removed.

These observations represent associations within the supplied dataset and do not establish clinical causation or population-level disease prevalence.

## Model Explainability

Permutation importance was implemented to understand how individual clinical features contribute to model predictions.

Additional analysis included:

- Feature importance visualization.
- Training and validation performance comparison.
- ROC curve analysis.
- Precision-recall analysis.
- Confusion matrix visualization.
- Subgroup performance assessment.
- Probability-based patient prediction.

Model feature importance does not establish the medical importance or causal effect of a clinical variable.

## New Patient Prediction

A reusable prediction function was developed to demonstrate classification using new patient clinical information.

The function:

- Accepts patient clinical attributes.
- Validates input features and documented categorical values.
- Applies the trained preprocessing pipeline.
- Generates an estimated disease probability.
- Applies the optimized classification threshold.
- Returns the predicted disease class and probability.

### Example Prediction Output

```text
ADVANCED HEART DISEASE PREDICTION

Model: SVM
Estimated Disease Probability: 22.75%
Classification Threshold: 0.450
Predicted Class: 0 - Heart Disease Absent

Academic demonstration only.
Not a medical diagnosis.
```

The estimated probability is a model output and should not be interpreted as a clinically calibrated disease risk.

## Model Serialization

The final trained model was saved using Joblib.

**Model filename:**

`heart_disease_prediction_model.pkl`

The serialized artifact includes:

- Trained SVM classification pipeline.
- Preprocessing transformations.
- Selected classification threshold.
- Input feature names.
- Allowed categorical values.
- Model evaluation metrics.
- Nested cross-validation results.
- Library version information.
- Model validation disclaimer.

The notebook also exports evaluation reports and model artifacts into an optional ZIP archive.

## Challenges Faced and Solutions

| Challenge | Technique Used |
|---|---|
| Separate feature and label datasets | Merged using unique patient identifiers |
| Mixed numerical and categorical features | ColumnTransformer and One-Hot Encoding |
| Different numerical feature scales | StandardScaler and RobustScaler |
| Limited patient records | Stratified splitting and cross-validation |
| Rare categorical values | Category validation and appropriate encoding |
| Skewed clinical distributions | Distribution analysis and robust preprocessing |
| Potential outliers | IQR-based detection while retaining valid values |
| Model overfitting | Regularization and hyperparameter tuning |
| Data leakage | Fold-specific preprocessing pipelines |
| Model selection reliability | Nested cross-validation |
| False-positive and false-negative trade-offs | Classification threshold optimization |
| Model interpretability | Permutation importance |
| Demographic representation differences | Subgroup performance analysis |
| Model reproducibility | Joblib serialization and version tracking |

## Recommendations for Hospitals

Based on the project findings, the following recommendations were proposed:

- Explore machine learning as an investigational clinical decision-support tool.
- Combine model predictions with clinical examination and appropriate diagnostic testing.
- Support established cardiovascular screening and preventive healthcare pathways.
- Monitor clinically relevant factors such as blood pressure, cholesterol, diabetes, and exercise-related symptoms.
- Validate the model using larger and independent patient datasets.
- Assess model performance across demographic and clinical subgroups.
- Establish clinically appropriate classification thresholds with medical professionals.
- Protect patient information and maintain appropriate access controls.
- Monitor model performance and data drift.
- Maintain human oversight for all clinical decisions.

A negative model prediction must not be used to rule out heart disease or delay appropriate medical evaluation.

## Limitations

- The dataset contains only 180 patient records.
- The retrospective test set contains only 36 patients.
- The original test set was inspected before advanced model experimentation.
- Selecting the best candidate from twelve models introduces model-selection optimism.
- The dataset has unequal demographic representation.
- Certain clinical categories contain very few observations.
- Model probabilities have not been independently calibrated.
- External clinical validation has not been performed.
- The model predicts the supplied disease-presence label, not future heart attacks or disease onset.
- The model is intended for academic research and is not a clinically approved diagnostic system.

## Future Enhancements

- Incorporate larger and more diverse cardiovascular datasets.
- Perform independent external and prospective validation.
- Explore additional clinically relevant patient attributes.
- Implement SHAP-based model explainability.
- Improve probability calibration.
- Evaluate demographic fairness and subgroup reliability.
- Develop a Streamlit-based interactive prediction dashboard.
- Build a FastAPI-based model inference service.
- Implement model monitoring and automated retraining.
- Evaluate clinical workflow integration with healthcare professionals.

## Repository Structure

```text
Heart-Disease-Prediction/
│
├── PRCP_1016_HeartDiseasePrediction.ipynb
├── PRCP-1016-HeartDieseasePred.docx
├── README.md
├── requirements.txt
│
├── values.csv
├── labels.csv
│
└── heart_disease_outputs/
    ├── heart_disease_prediction_model.pkl
    └── Model evaluation reports
```

The output directory and model artifacts are generated when the notebook is executed.

## Installation and Usage

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

Alternatively:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost catboost joblib jupyter ipython
```

### 3. Download the Dataset

Download the project dataset and place `values.csv` and `labels.csv` in the notebook's working directory.

### 4. Run the Notebook

```bash
jupyter notebook
```

Open `PRCP_1016_HeartDiseasePrediction.ipynb` and execute all cells sequentially.

Alternatively, open the notebook in Google Colab and upload the two CSV files when prompted.

### 5. Generate the Trained Model

After completing model training and evaluation, the notebook generates the serialized model and evaluation reports in the `heart_disease_outputs` directory.

## Conclusion

This project demonstrates an end-to-end supervised machine learning workflow for heart disease classification using clinical patient data.

Through comprehensive data analysis, preprocessing, hyperparameter tuning, ensemble learning, nested cross-validation, and classification threshold optimization, the final Support Vector Machine model achieved:

- **91.67% Retrospective Test Accuracy**
- **83.35% Nested Cross-Validation Accuracy**
- **100% Retrospective Test Recall**
- **91.43% Retrospective Test F1-Score**
- **0.9656 Retrospective Test ROC-AUC**

The results demonstrate the potential of machine learning for healthcare analytics while emphasizing the importance of independent validation, model interpretability, and responsible clinical application.

## Skills Demonstrated

- Python Programming
- Supervised Machine Learning
- Binary Classification
- Exploratory Data Analysis
- Data Cleaning and Preprocessing
- Feature Engineering
- Statistical Analysis
- Ensemble Learning
- Hyperparameter Tuning
- Nested Cross-Validation
- Classification Threshold Optimization
- Model Evaluation and Selection
- Model Explainability
- Model Serialization
- Healthcare Analytics

## Author

**Venkateswarlu Vennampalli**

B.Tech – Computer Science and Engineering

## Acknowledgements

- Project dataset and capstone project guidelines.
- Scikit-learn, XGBoost, and CatBoost development communities.
- Open-source Python and machine learning communities.

## Disclaimer

This project is developed for academic and educational purposes only. It is not a substitute for professional medical advice, clinical diagnosis, or treatment.
