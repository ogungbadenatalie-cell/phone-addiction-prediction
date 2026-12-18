import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)
df=pd.read_csv('train (1).csv')
print(df.head())
print(df.info())
'''
df['bt_per_bd']=df['bathrooms']/df['bedrooms']
df['price']=np.log(df['price'])
df['bathrooms_per_house']=df['bathrooms']/df['bedrooms']+df['bathrooms']/df['livingRooms']
numeric_df=df.select_dtypes(include=['number'])
plt.figure(figsize=(15,20))
price_corr=numeric_df.corr()[['price']].sort_values(by='price',ascending=False)
sns.heatmap(price_corr,annot=True,cmap='YlOrRd',vmin=-1,vmax=1)
plt.show()'''
#print(df.groupby('postcode')['price'].mean())

class company:
    def __init__(self,department,age,years_of_experience):
        self.department=department
        self.age=age
        self.years_of_experience=years_of_experience

    def is_eligible(self):
        print(self.department=='executive' and self.age>50 and self.years_of_experience>5)

class employee(company):
    def __init__(self,first_name,last_name,age,years_of_experience,department,salary):
        super().__init__(department,age,years_of_experience)
        self.first_name=first_name
        self.last_name=last_name
        self.salary=salary
meh=employee('natalie','ogungbade',18,20,'executive',100000)
print(meh.first_name)
meh.is_eligible()
print(meh.department)
print(meh.salary)