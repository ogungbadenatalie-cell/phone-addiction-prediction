# Phone Addiction Prediction

## Overview

This project explores the use of machine learning to predict phone addiction using behavioural and lifestyle-related features.

The objective is to build a classification model that predicts whether an individual falls into the phone-addiction category using information such as daily screen time, social media usage, gaming hours, sleep patterns, app usage, stress levels, and academic/work impact.

The project focuses on exploratory data analysis, feature engineering, custom missing-value imputation, and building a machine learning pipeline for classification.

## Dataset

The training dataset contains 691,369 observations and 14 columns.

Features include:

- Age
- Gender
- Daily screen time
- Social media hours
- Gaming hours
- Work/study hours
- Sleep hours
- Notifications per day
- App opens per day
- Weekend screen time
- Stress level
- Academic/work impact

**Target variable:** `addicted_label`

## Exploratory Data Analysis (EDA)

Initial exploration involved examining the dataset's structure, data types, missing values, and numerical relationships.

A correlation heatmap was used to investigate relationships between numerical variables and identify potential patterns within the dataset.

## Feature Engineering

I explored creating additional features to capture relationships between different behavioural variables.

The engineered features included:

- `study_hr_ratio`: Relationship between work/study hours and combined social media and gaming hours.
- `sleep_hr_points`: Difference between eight hours and recorded sleep hours.
- `app_notification_minus`: Difference between app opens and notifications received.
- `social_media_daily_ratio`: Proportion of daily screen time spent on social media.

Age was also grouped into categories to support group-based imputation.

## Custom Missing Value Imputation

Rather than relying entirely on mean and median imputation across the entire dataset, I explored using age and gender to identify more specific patterns in missing numerical values.

I implemented custom transformers using Scikit-learn's `BaseEstimator` and `TransformerMixin`.

The approach involved:

1. Imputing missing age values using the median.
2. Imputing missing gender values using the mode.
3. Creating age groups.
4. Grouping observations by age group and gender.
5. Using group-specific means or medians to impute missing numerical values.
6. Using overall column statistics as a fallback when a particular group had no available values.

I also implemented a separate transformer for categorical missing-value imputation using the mode.

These transformations were incorporated into the machine learning pipeline to ensure that preprocessing was fitted as part of the training process.

## Model Development

The final model uses **XGBoost Classifier**.

A Scikit-learn Pipeline was constructed to combine:

- Custom missing-value imputation.
- Feature engineering.
- Temporary feature removal.
- One-hot encoding for categorical variables.
- Standard scaling for numerical variables.
- XGBoost classification.

The dataset was split into training and validation sets using an 80:20 split, with a random state of 42.

## Model Evaluation

The model was evaluated using the Area Under the ROC Curve (ROC-AUC).

I selected ROC-AUC because it evaluates the model's ability to distinguish between classes across different classification thresholds, rather than relying on a single decision threshold.

**Validation ROC-AUC: 0.9503**

This indicates strong class-ranking performance on the held-out validation set.

## Prediction and Submission

After fitting the pipeline, predicted probabilities were generated for the separate test dataset.

The predictions were exported into a CSV submission file containing:

- `id`
- `addicted_label` (predicted probability)

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## Key Learning Outcomes

- Exploratory data analysis on a large dataset.
- Building custom Scikit-learn transformers.
- Developing group-based missing-value imputation strategies.
- Feature engineering using behavioural variables.
- Combining preprocessing and model training into a single pipeline.
- Understanding ROC-AUC for binary classification.
- Generating probability-based predictions for submission.