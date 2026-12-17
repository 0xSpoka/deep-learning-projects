import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.preprocessing import MinMaxScaler


# loading the dataset
df_car = pd.read_csv('Car_Purchasing_Data.csv', encoding = 'ISO-8859-1')

# cleaning the dataframe
## removing the non-important features and the target feature
X = df_car.drop(['Customer Name', 'Customer e-mail', 'Country', 'Car Purchase Amount'], axis = 1)

## getting the values of the target feature
y = df_car['Car Purchase Amount']

### reshaping the values of y
y = y.values.reshape(-1,1)

## applying feature scaling to the matrix X and the target Y using Normalization

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

y_scaled = scaler.fit_transform(y)