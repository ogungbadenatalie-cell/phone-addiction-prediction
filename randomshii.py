import pandas as pd
from sklearn import datasets
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.tree import DecisionTreeClassifier

# dataset of random numbers

'''data = {
    'Age': [22, 25, 30, 35, 40, 28, 32, 45, 50, 27, 38, 29, 42, 31, 26],

    'Salary': [25000, 30000, 50000, 70000, 90000,
               40000, 60000, 100000, 120000, 35000,
               80000, 45000, 95000, 55000, 32000],

    'Credit_Score': [500, 550, 620, 700, 750,
                     600, 680, 780, 800, 580,
                     720, 610, 760, 690, 540],

    'Approved': [0, 0, 1, 1, 1,
                 0, 1, 1, 1, 0,
                 1, 0, 1, 1, 0]
}
dataframe = pd.DataFrame(data)
predictions = dataframe[['Age', 'Salary', 'Credit_Score',]]
valuess=dataframe[['Approved']]

x_train,x_test,y_train,y_test=train_test_split(predictions,valuess,test_size=0.2,random_state=10)

scaler=StandardScaler()

x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

model=LogisticRegression()
model.fit(x_train,y_train)
fin=model.predict(x_test)

accuracy=accuracy_score(y_test,fin)

print('predictions',fin)
print('actual values', y_test.values)
print('accuracy', accuracy)
print('weights', model.coef_)
print('intercept', model.intercept_)'''

#iris dataset

iris = datasets.load_iris()
dt=pd.DataFrame(iris.data,
                columns=iris.feature_names
                )
dt['y_values']=iris.target

x=dt.drop('y_values',axis=1)
y=dt['y_values']

x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.2,random_state=10)

scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
model=KNeighborsClassifier(n_neighbors=6)
model.fit(x_train,y_train)
fin=model.predict(x_test)
accuracy=accuracy_score(y_test,fin)
print('predictions',fin)
print('actual values', y_test.values)
print('accuracy', accuracy)
print(classification_report(y_test,fin))
print(confusion_matrix(y_test,fin))




