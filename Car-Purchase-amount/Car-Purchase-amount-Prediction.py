import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import tensorflow.keras
from keras.models import Sequential 
from keras.layers import Dense 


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

# splitting the dataset to training and test datasets
X_train , X_test ,y_train, y_test = train_test_split(X_scaled, y_scaled , test_size= 0.25)

# building the model

model = Sequential()

## creating the first layer with 25 neuron and using relu as an activation function
model.add(Dense(50, input_dim = 5, activation = 'relu'))

## creating the  second hidden layer with 25 neuron and using relu as an activation function
model.add(Dense(50, activation = 'relu'))

## creating the output layer with one neuron and linear activation function to generate a suitable output 
model.add(Dense(1 , activation = 'linear'))


## compiling the model using adam optimizer 
model.compile(optimizer= 'adam', loss = 'mean_squared_error')

## training the model  in 100 epochs  
epoch_hist = model.fit(X_train, y_train, epochs = 50 , batch_size = 25 , verbose = 1, validation_split = 0.2)

# testing the model on the testing set 
y_predict = model.predict(X_test)

print(np.concatenate((y_predict.reshape(len(y_predict), 1), y_test.reshape(len(y_test), 1)), 1))