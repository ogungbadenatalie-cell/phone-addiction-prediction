"""
All-in-one sklearn pipeline reference (Titanic).

Covers: custom transformer classes (fit/transform), nested Pipelines,
ColumnTransformer, baseline, cross-validation, hyperparameter tuning with
nested parameter names, evaluation, feature importance.

The point of the classes: fit() LEARNS something from training data and stores
it on self with a trailing underscore (medians_, bounds_). transform() only
APPLIES what was learned. That split is what prevents data leakage.
"""
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import BaseEstimator, TransformerMixin, OneToOneFeatureMixin
from sklearn.utils.validation import check_is_fitted
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_auc_score)


# =====================================================================
# 1. CUSTOM TRANSFORMERS
# Rules: __init__ only stores parameters (no logic, no data).
#        fit(X, y=None) learns state, ends with `return self`.
#        transform(X) applies state and returns the transformed data.
#        BaseEstimator gives get_params/set_params (needed for GridSearchCV
#        and cloning). TransformerMixin gives fit_transform for free.
# =====================================================================

class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill missing values in `target_col` with the median of that row's
    `group_col` group (e.g. missing age -> median age of that pclass).
    Stateful: the group medians are learned from TRAIN data only."""

    def __init__(self, group_col, target_col):
        self.group_col = group_col
        self.target_col = target_col

    def fit(self, X, y=None):
        self.medians_ = X.groupby(self.group_col)[self.target_col].median()
        self.global_median_ = X[self.target_col].median()  # fallback for unseen groups
        return self

    def transform(self, X):
        check_is_fitted(self, ['medians_', 'global_median_'])
        X = X.copy()  # never mutate the caller's data
        fill = X[self.group_col].map(self.medians_).fillna(self.global_median_)
        X[self.target_col] = X[self.target_col].fillna(fill)
        return X


class FeatureAdder(BaseEstimator, TransformerMixin):
    """Feature engineering. Stateless: nothing to learn, so fit just
    returns self. It still needs a fit method so it works in a Pipeline.
    We record n_features_in_ so sklearn can tell it has been fitted
    (a Pipeline checks its last step for fitted state)."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = X.copy()
        X['family_size'] = X['sibsp'] + X['parch'] + 1
        X['is_alone'] = (X['family_size'] == 1).astype(int)
        X['log_fare'] = np.log1p(X['fare'])  # fare is heavily right-skewed
        return X


class QuantileClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to the [lower, upper] quantiles learned in fit.
    Works on arrays (it sits inside the numeric sub-pipeline, after the
    imputer). OneToOneFeatureMixin supplies get_feature_names_out, which
    ColumnTransformer needs to name output columns."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.low_ = np.quantile(X, self.lower, axis=0)
        self.high_ = np.quantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        check_is_fitted(self, ['low_', 'high_'])
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)


# =====================================================================
# 2. LOAD, INSPECT, DROP LEAKY / REDUNDANT COLUMNS
# =====================================================================
df = sns.load_dataset('titanic')
print(df.shape)
df.info()
print(df.isna().sum())
print(df['survived'].value_counts(normalize=True))

# alive = target as text (leakage). who/adult_male = derived from sex/age.
# class = pclass, embark_town = embarked. deck = ~77% missing.
df = df.drop(columns=['alive', 'who', 'adult_male', 'class', 'embark_town', 'deck'])

X = df.drop(columns='survived')   # 2D DataFrame
y = df['survived']                # 1D Series

# Split BEFORE fitting anything. stratify=y keeps the class ratio equal.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =====================================================================
# 3. NESTED PIPELINES
#
#   full pipeline
#   ├── engineer            (Pipeline, works on DataFrames)
#   │     ├── group_age     GroupMedianImputer
#   │     └── features      FeatureAdder
#   ├── prep                (ColumnTransformer, routes columns by name)
#   │     ├── num           (Pipeline) impute -> clip -> scale
#   │     └── cat           (Pipeline) impute -> one-hot
#   └── model               the estimator
#
# A Pipeline's steps run in order; each step's output feeds the next.
# ColumnTransformer runs different sub-pipelines on different columns in
# parallel and stacks the results side by side.
# =====================================================================

# these exist only AFTER FeatureAdder runs, so the ColumnTransformer
# (which comes after it) can reference them
numeric_cols = ['age', 'sibsp', 'parch', 'fare', 'pclass',
                'family_size', 'is_alone', 'log_fare']
categorical_cols = ['sex', 'embarked']

engineer = Pipeline([
    ('group_age', GroupMedianImputer(group_col='pclass', target_col='age')),
    ('features', FeatureAdder()),
])

numeric_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),   # safety net for any leftovers
    ('clip', QuantileClipper(lower=0.01, upper=0.99)),
    ('scale', StandardScaler()),
])

categorical_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])

preprocess = ColumnTransformer([
    ('num', numeric_pipe, numeric_cols),
    ('cat', categorical_pipe, categorical_cols),
])


def make_pipeline(model):
    return Pipeline([
        ('engineer', engineer),
        ('prep', preprocess),
        ('model', model),
    ])


# =====================================================================
# 4. BASELINE + MODELS + CROSS-VALIDATION
# cross_val_score refits the WHOLE pipeline inside each fold, so the
# imputers, clipper and scaler only ever learn from that fold's training
# part. That is why everything lives in the pipeline.
# =====================================================================
models = {
    'baseline (most frequent)': DummyClassifier(strategy='most_frequent'),
    'logistic regression': LogisticRegression(max_iter=1000),
    'random forest': RandomForestClassifier(n_estimators=200, random_state=42),
}

fitted = {}
for name, clf in models.items():
    pipe = make_pipeline(clf)
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring='accuracy')
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    fitted[name] = pipe
    print(f'\n=== {name} ===')
    print(f'CV accuracy: {cv.mean():.3f} (+/- {cv.std():.3f})')
    print(f'Test accuracy: {accuracy_score(y_test, preds):.3f}')

# =====================================================================
# 5. HYPERPARAMETER TUNING WITH NESTED PARAMETER NAMES
# Syntax: <step>__<substep>__<param>. Double underscore walks down the
# nesting. You can tune the model AND preprocessing in one search.
# =====================================================================
param_grid = {
    'model__n_estimators': [100, 300],
    'model__max_depth': [None, 5, 8],
    'prep__num__clip__upper': [0.95, 0.99],   # tune YOUR custom transformer
}
search = GridSearchCV(
    make_pipeline(RandomForestClassifier(random_state=42)),
    param_grid, cv=5, scoring='roc_auc', n_jobs=-1,
)
search.fit(X_train, y_train)
print('\nBest params:', search.best_params_)
print(f'Best CV AUC: {search.best_score_:.3f}')
# 12 combos x 5 folds = 60 fits. Know your fit count before you search.
# For big grids use RandomizedSearchCV(n_iter=...) instead.

# =====================================================================
# 6. FINAL EVALUATION ON THE UNTOUCHED TEST SET
# =====================================================================
best = search.best_estimator_
preds = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]   # P(survived); threshold tuning uses this

print(f'\nTest accuracy: {accuracy_score(y_test, preds):.3f}')
print(f'Test ROC-AUC:  {roc_auc_score(y_test, proba):.3f}')
print('\nConfusion matrix (rows=actual, cols=predicted):\n',
      confusion_matrix(y_test, preds))
print('\n', classification_report(y_test, preds))

# =====================================================================
# 7. WHAT DID THE MODEL LEARN?
# =====================================================================
names = best.named_steps['prep'].get_feature_names_out()
importances = best.named_steps['model'].feature_importances_
print(pd.Series(importances, index=names).sort_values(ascending=False))

# Inspecting what a custom transformer learned (the trailing-underscore state):
print('\nLearned age medians by pclass:\n',
      best.named_steps['engineer'].named_steps['group_age'].medians_)
