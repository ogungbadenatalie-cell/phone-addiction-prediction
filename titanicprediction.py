import pandas as pd
import seaborn as sns
from matplotlib import pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit as ss, GridSearchCV
from sklearn.pipeline import Pipeline as pp
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder\


# STEP 1:this is to analyse the data and to see what is relevant and what isnt
pd.set_option('display.max_columns', None)
dt=pd.read_csv('train.csv')
print(dt.info())
#im removing name,ticket, and filling in the values for cabin, and maybe
# converting it becaise i think it wpuld be relevant i dont know
sns.heatmap(dt.corr(numeric_only=True),cmap='YlGnBu')# to check for the correlation using grid
plt.show()
# the mmost relevant two are class and fare. theyre clearly well correlated but the question is how can
# i make the system prioritise those two the mmost if thst makes sense


#STEP 2: this is to ensure data is distributed equally amongst the training and the testing for better accuracy
stratify_target=(dt['Survived'].astype(str)+'_'+dt['Pclass'].astype(str)+'_'+dt['Sex'].astype(str))
split=ss(n_splits=5,test_size=0.2,random_state=42)
for xy_trainn,xy_testt in split.split(dt,stratify_target):
    xy_train=dt.iloc[xy_trainn]
    xy_test=dt.iloc[xy_testt]

#STEP 3: define x and y
x=xy_train.drop('Survived',axis=1)
y=xy_train['Survived']
x_test=xy_test.drop('Survived',axis=1)
y_test=xy_test['Survived']

#STEP 4: this is the preprocessing stage. here imputing , scaling and encodinf is done using the onehot encoder
num=['Age','Fare']
cat=['Sex','Embarked']
droping=['PassengerId','Name','Ticket','Cabin']
num_trans=pp([
    ('imputer',SimpleImputer(strategy='median')),
    ('scaler',StandardScaler()),
])
cat_trans=pp([
    ('imputer',SimpleImputer(strategy='most_frequent')),
    ('encoder',OneHotEncoder(handle_unknown='ignore'))
])
col_trans=ColumnTransformer(transformers=[
    ('num',num_trans,num),
    ('cat',cat_trans,cat),
    ('dropper','drop',droping)
],
remainder='passthrough')
'''
#gridsearch type shii
rf_param_grid={
    'model__n_estimators':[50,100,4000],
    'model__max_depth':[None,5,10,20],
    'model__min_samples_split':[2,5,30]
}
dt_param_grid={
    'model__criterion':['gini','entropy'],
    'model__max_depth':[None,20,50,100],
    'model__min_samples_leaf':[2,8,20]
}
kn_param_grid={
    'model__n_neighbors':[3,5,7,11],
    'model__weights':['uniform','distance'],
    'model__metric':['euclidean','manhattan']
}




gris_search=GridSearchCV(
    estimator=pipeline,
    param_grid=kn_param_grid,
    cv=5,
    scoring='accuracy',
    n_jobs=-1
)

grid_search=gris_search.fit(x,y)
print(grid_search.best_params_)
'''

pipeline=pp([
    ('preprocessor',col_trans),
    ('model',KNeighborsClassifier())
    ])

pipeline.fit(x,y)
fin = pipeline.predict(x_test)


accuracy = accuracy_score(y_test,fin)
print(accuracy)
df=pd.read_csv('test.csv')
finale=pipeline.predict(df)
print(finale)

submission=pd.DataFrame({
    'PassengerId':df['PassengerId'],
    'Survived':finale
})
submission.to_csv('submission.csv',index=False)








