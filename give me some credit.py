import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import BaseEstimator, TransformerMixin


pd.set_option('display.max_columns',None)
pd.set_option('display.max_rows',None)
dt_train=pd.read_csv('cs-training.csv.zip')
dt2=pd.read_csv('cs-test.csv.zip')
dt=pd.concat([dt_train,dt2],ignore_index=True)
dt=dt.drop(['Unnamed: 0'],axis=1)

# corr=dt.corr(numeric_only=True)
# plt.figure(figsize=(15,15))
# sns.heatmap(corr,annot=True,cmap='YlOrRd')
# plt.show()

dt.rename(columns={'SeriousDlqin2yrs':'target',
                   'RevolvingUtilizationOfUnsecuredLines':'creditloanratio',
                   'NumberOfTime30-59DaysPastDueNotWorse':'30-59paymentdue',
'NumberOfOpenCreditLinesAndLoans ':'no-creditloans',
'NumberOfTimes90DaysLate':'90paymentdue',
'NumberRealEstateLoansOrLines':'no-property-loans',
'NumberOfTime60-89DaysPastDueNotWorse':'60-89paymentdue',

},inplace=True)

# #creditloanratio
print(dt.info())
print(dt.head())
# print('description',dt['creditloanratio'].describe())#over 5000 rows with values over one, nott the problem i need the outliers
# # #has a very strong std
# # print('skewness',dt['creditloanratio'].skew())
# # print('median:',dt['creditloanratio'].median())
# # print('99 percentile',dt['creditloanratio'].quantile(0.99))
# # print(dt[dt['creditloanratio']>1].sort_values('creditloanratio',ascending=False).head(100))
# # lowcredit=dt[dt['creditloanratio']<1]
# # highcredit=dt[(dt['creditloanratio']>1) & (dt['creditloanratio']<10)]
# # print(highcredit.describe())
# # print(highcredit['target'].value_counts())
# # until_10=dt[dt['creditloanratio']>10]
# # until_20=dt[dt['creditloanratio']>20]
# # until_50=dt[dt['creditloanratio']>50]
# # until_100=dt[dt['creditloanratio']>100]
# # until_1000=dt[dt['creditloanratio']>1000]
# # print(len(until_1000))
# # print(len(until_100))
# # print(len(until_50))
# # print(len(until_20))
# # print(len(until_10))
# # print(len(highcredit))
# # print(len(lowcredit))
# # print('MEANSSS')
# # print(lowcredit['target'].mean())
# # print(highcredit['target'].mean())
# # print(until_10['target'].mean())
# # print(until_20['target'].mean())
# # print(until_50['target'].mean())
# # print(until_100['target'].mean())
# # print(until_1000['target'].mean())
# print('AGE DESCRIPTION',dt['age'].describe())# will come back to this i havent figured itt out yet but i will
# print('30-59',dt['30-59paymentdue'].describe())#will classify this into good bad terrible or smth like that
# # print('30-59 CLASSIFIED',dt['30-59paymentdue'].value_counts())
# # over90=dt[dt['30-59paymentdue']>90]
# # print('description of over 90\n#',over90.describe())
# # print('median',over90.median())
# print('DEBT RATIO\n',dt['DebtRatio'].describe())
# # dt.boxplot(column='DebtRatio',by='target')
# # plt.xticks(rotation=90)
# # plt.show()
# # print(dt[dt['DebtRatio']>100000])
# print('MONTHLYINCOME\n',dt['MonthlyIncome'].describe())
# nan_rows=dt[dt['MonthlyIncome'].isna()]
# print('length of nanisna cols\n',len(nan_rows))
# print(nan_rows.head(50))
# plt.figure(figsize=(10,10))
# sns.heatmap(dt.corr()[['MonthlyIncome']],cmap='coolwarm',annot=True)
# plt.show()
# print(nan_rows.describe())
# print(len(nan_rows[nan_rows['age']>50]))
# print(len(nan_rows[nan_rows['NumberOfOpenCreditLinesAndLoans']>0]))
# print('NOOFCREDIT\n',dt['NumberOfOpenCreditLinesAndLoans'].value_counts())
# print('NOOFCREDIT\n',nan_rows['NumberOfOpenCreditLinesAndLoans'].value_counts())
#
# dt.boxplot(column='NumberOfOpenCreditLinesAndLoans',by='target')
# plt.show()
# print(dt['NumberOfDependents'].describe())
# print(nan_rows['no-property-loans'].value_counts())
# print(dt.groupby('no-property-loans')['MonthlyIncome'].mean())
# print(dt['no-property-loans'].value_counts())



dt['total_payments']=(dt['90paymentdue']+dt['60-89paymentdue']+dt['30-59paymentdue'])

conditions=[
dt['total_payments']<=5,
dt['total_payments'] <= 10,
dt['total_payments'] <= 20,
dt['total_payments'] >20,
    ]
valuess=[1,2,3,4]
dt['payment_condition']=np.select(conditions,valuess)


train = dt.iloc[:len(dt_train)]

test = dt.iloc[len(dt_train):]
x_trainn=train.drop('target',axis=1)
y_trainn=train['target']

x_train,x_test,y_train,y_test=train_test_split(
    x_trainn,y_trainn,test_size=0.2,random_state=42,
    stratify=y_trainn

)


class dependent_transformer(BaseEstimator, TransformerMixin):
    def fit(self, x, y=None):
        self.median = x['NumberOfDependents'].median()
        return self

    def transform(self, x):
        x = x.copy()
        x['NumberOfDependents'] = x['NumberOfDependents'].fillna(self.median)
        return x


class median_transformer(BaseEstimator, TransformerMixin):
    def __init__(self, nod='NumberOfDependents', minc='MonthlyIncome'):
        self.nod = nod
        self.minc = minc

    def fit(self, x, y=None):
        self.median = x.groupby(self.nod)[self.minc].median()
        self.mincmedian = x[self.minc].median()
        return self

    def transform(self, x):
        x = x.copy()
        missing = x[self.minc].isna()
        outlaws = x.loc[missing, self.minc].map(self.median)
        outlaws = outlaws.fillna(self.mincmedian)
        x.loc[missing, self.minc] = outlaws
        return x
class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fills missing MonthlyIncome with the median income of people who
    share the same NumberOfDependents, instead of one global median
    for everyone."""

    def __init__(self, group_col='NumberOfDependents', target_col='MonthlyIncome'):
        self.group_col = group_col
        self.target_col = target_col

    def fit(self, X, y=None):#what does y = none mean?
        self.group_medians_ = X.groupby(self.group_col)[self.target_col].median()
        self.global_median_ = X[self.target_col].median()
        return self

    def transform(self, X):
        X = X.copy()#what does this mean?
        missing = X[self.target_col].isna()
        filled = X.loc[missing, self.group_col].map(self.group_medians_)# do not understand# the loc, i think it means fill missing valuues with median which is what i want , but i dont understand exactloy what map and loc do
        filled = filled.fillna(self.global_median_)  # covers groups unseen in training # what could be missed exactly?
        X.loc[missing, self.target_col] = filled
        return X

#
# imputee=['NumberOfDependents']
# col_trans=ColumnTransformer(transformers=[('imputer',SimpleImputer(strategy='median'),imputee)]
#                             ,remainder='passthrough').set_output(transform='pandas')
# i think im still going to use the column transformer, but i just want to write this for experience i guess
model=Pipeline([('imputer',dependent_transformer()),
                ('minc-imputer',median_transformer()),
                            ('model',RandomForestClassifier(random_state=42,class_weight='balanced',
            max_depth=10,min_samples_leaf= 5,min_samples_split=5,n_estimators=300))])
# param_grid={
#     'model__n_estimators':[100,300],
#     'model__min_samples_split':[5,10],
#     'model__min_samples_leaf':[3,5],
#     'model__max_depth':[10,30],
#     }
# grid_search=GridSearchCV(estimator=model,
#                          param_grid=param_grid,
#                          cv=5,
#                          scoring='recall',
#                          n_jobs=-1,)
# grid_search.fit(x_train,y_train)
# print(grid_search.best_params_)
#fin=model.predict_proba(x_test)[:,1]
# print('accuracy of data\n',accuracy_score(y_test,fin))
# print('confusion matrix\n',confusion_matrix(y_test,fin))
# print('classification report\n',classification_report(y_test,fin))
# for t in [0.1, 0.2, 0.3, 0.4, 0.5]:
#     fin_t = (fin > t).astype(int)
#     p = precision_score(y_test, fin_t)
#     r = recall_score(y_test, fin_t)
#     f1 = f1_score(y_test, fin_t)
#     print(f"threshold={t}  precision={p:.2f}  recall={r:.2f}  f1={f1:.2f}")
#fin_fin=(fin>0.4).astype(int)
model.fit(x_train,y_train)
fin=model.predict(x_test)
final_fin=(fin>0.6).astype(int)
print(classification_report(y_test,final_fin))









