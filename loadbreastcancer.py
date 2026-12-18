from sklearn.datasets import load_breast_cancer
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

cancur=load_breast_cancer()
#this is used to read and understand the data
'''print(cancur.feature_names)
print(cancur.data)
print(cancur.target_names)
print(cancur.target)'''

pandashii=pd.DataFrame(cancur.data,
                       columns=cancur.feature_names)

pandashii['resultss']=cancur.target
x=pandashii.drop('resultss',axis=1)
y=pandashii['resultss']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.1,random_state=42)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)

model=RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x_train,y_train)
model.fit(x_train,y_train)
finii=model.predict(x_test)

accuracy=accuracy_score(finii,y_test)

print('predictions:',finii)
print('actual_values:',y_test.values)
print('accuracy:',accuracy)
print('classification report:',classification_report(y_test,finii))
print('confusion matrix:',confusion_matrix(y_test,finii))

print(pandashii.shape)
print(len(pandashii.columns))
print(len(pandashii[pandashii['resultss']==0]))
print(len(pandashii[pandashii['resultss']==1]))

print(pandashii.groupby('resultss').mean())

