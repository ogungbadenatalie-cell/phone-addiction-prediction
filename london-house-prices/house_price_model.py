import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.metrics import (mean_absolute_error, median_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split,cross_val_score,KFold,RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, TargetEncoder
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import randint


df = pd.read_csv('train (1).csv')
df = df.drop(columns=[ 'ID', 'country'], errors='ignore')
df = df.drop_duplicates()

x_trainn = df.drop('price', axis=1)
y_trainn = df['price']
x_train, x_test, y_train, y_test = train_test_split(
    x_trainn, y_trainn, random_state=42, test_size=0.2)


def clean_rows(X):
    X = X.copy()
    X['bath_is_9'] = (X['bathrooms'] == 9).astype(int)
    X['area_missing'] = X['floorAreaSqM'].isna().astype(int)
    X['energy_missing'] = X['currentEnergyRating'].isna().astype(int)
    X.loc[X['bathrooms'] == 9, 'bathrooms'] = np.nan   # treat the 9s as missing
    return X


class london_distance(BaseEstimator, TransformerMixin):
    def __init__(self, lat_col='latitude', lon_col='longitude',
                 centre_lat=51.5074, centre_lon=-0.1278):
        self.lat_col = lat_col
        self.lon_col = lon_col
        self.centre_lat = centre_lat
        self.centre_lon = centre_lon

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        dlat = X[self.lat_col] - self.centre_lat
        dlon = (X[self.lon_col] - self.centre_lon) * 0.62
        X['location'] = np.sqrt(dlat ** 2 + dlon ** 2) * 111
        return X


floor_cols = ['floorAreaSqM', 'bathrooms', 'bedrooms', 'livingRooms']
cat_col = ['tenure', 'propertyType']
num_col = ['latitude', 'longitude', 'sale_month', 'sale_year', 'location',
           'bath_is_9', 'area_missing', 'energy_missing']
energy_rt = ['currentEnergyRating']

rooms = Pipeline([
    ('area_median', ColumnTransformer(
        [('area', SimpleImputer(strategy='median'), [0])],
        remainder='passthrough')),
   # ('rooms_knn', KNNImputer(n_neighbors=5)),
])

catcat = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan))
])

energy_rt_encode = Pipeline([
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('encoder', OrdinalEncoder(
        categories=[list('ABCDEFG') + ['missing']],
        handle_unknown='use_encoded_value',
        unknown_value=np.nan))
])

transformer = ColumnTransformer([
    ('rooms', rooms, floor_cols),
    ('energyrt', energy_rt_encode, energy_rt),
    ('cat', catcat, cat_col),
    ('num', 'passthrough', num_col),
    ('outcode', TargetEncoder(target_type='continuous', random_state=42), ['outcode']),
])

model = Pipeline([
    ('clean', FunctionTransformer(clean_rows)),
    ('distance', london_distance()),
    ('trans', transformer),
    ('model', RandomForestRegressor(max_depth=25, max_features=0.5, max_samples=0.7, min_samples_leaf=2, n_estimators=120,random_state=42)),
])

inversee = TransformedTargetRegressor(
    regressor=model,
    func=np.log1p,
    inverse_func=np.expm1
)

# kfold=KFold(n_splits=3,random_state=42,shuffle=True)

# cross_val=cross_val_score(inversee,x_train,y_train,cv=kfold,scoring='neg_mean_absolute_error',n_jobs=-1)
# mae_scores=-cross_val
# print(mae_scores,'MEAN',mae_scores.std())



# param_dist = {
#     'regressor__model__n_estimators': randint(100,150),
#     'regressor__model__min_samples_leaf': randint(1, 10),
#     'regressor__model__max_features': [0.3, 0.5, 0.7],
#     'regressor__model__max_depth':[12,16,20,25],
#     'regressor__model__max_samples':[0.5,0.7,0.8]

# }

# search = RandomizedSearchCV(inversee, param_dist, n_iter=10, cv=kfold,
#                             scoring='neg_mean_absolute_error',
#                             random_state=42, n_jobs=1,verbose=2)
#search.fit(x_train, y_train)

inversee.fit(x_train, y_train)

#print('best features\n',search.best_params_)
fin = inversee.predict(x_test)
print('RMSE  ', root_mean_squared_error(y_test, fin), '| y_test std:', y_test.std())
print('MAE   ', mean_absolute_error(y_test, fin))
print('MedAE ', median_absolute_error(y_test, fin))
print('R2    ', r2_score(y_test, fin))


res = x_test.copy()
res['actual'] = y_test
res['predicted'] = fin
res['abs_error'] = (res['actual'] - res['predicted']).abs()
res.to_csv('test_results.csv')

err = (y_test - fin) ** 2
top = err.sort_values(ascending=False)
print('share of squared error from top 20:', top.head(20).sum() / top.sum())
print('share from top 1%:', top.head(int(len(top) * 0.01)).sum() / top.sum())

abs_err = (y_test - fin).abs().sort_values(ascending=False)
print('top 20 share of absolute error:', abs_err.head(20).sum() / abs_err.sum())
print('top 1% kshare of absolute error:', abs_err.head(int(len(abs_err) * 0.01)).sum() / abs_err.sum())

print('median % perror:', ((y_test - fin).abs() / y_test).median() * 100)