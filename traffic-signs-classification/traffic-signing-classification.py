import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.utils import shuffle

from keras.models import Sequential
from keras.layers import  Conv2D , MaxPooling2D , AveragePooling2D ,Dense , Flatten, Dropout 
from keras.optimizers import Adam 
from keras.callbacks import TensorBoard

with open("./dataset/train.p", mode = 'rb') as training_data:
    train = pickle.load(training_data)
with open("./dataset/valid.p", mode = 'rb') as validation_data:
    valid = pickle.load(validation_data)
with open("./dataset/test.p", mode = 'rb') as testing_data:
    test = pickle.load(testing_data)


X_train , y_train = train['features'] , train['labels']
X_valid , y_valid = valid['features'] , valid['labels']
X_test , y_test = test['features'] , test['labels'] 

# Preparing the data
## shuffling the data
X_train , y_train = shuffle(X_train, y_train)

## making the images grey images
X_train_grey = np.sum(X_train/3 , axis = 3  , keepdims = True)
X_valid_grey = np.sum(X_valid/3 , axis = 3  , keepdims = True)
X_test_grey = np.sum(X_test/3 , axis = 3  , keepdims = True)

## normalizing the data
X_train_grey_norm = (X_train_grey - 128)/128
X_valid_grey_norm = (X_valid_grey - 128)/128 
X_test_grey_norm = (X_test_grey - 128)/128 

# building the model
cnn_model = Sequential()

## building the first conventional layer
cnn_model.add(Conv2D(filters = 6, kernel_size= (5 ,5 ), activation = 'relu' , input_shape = (32 ,32, 1)))
## downsampling the images 
cnn_model.add(AveragePooling2D())
cnn_model.add(Dropout(0.3))


## building the first conventional layer and downsampling the images
cnn_model.add(Conv2D(filters = 16, kernel_size= (5 ,5 ), activation = 'relu')) 
cnn_model.add(AveragePooling2D())
cnn_model.add(Dropout(0.3))


## flattening the image matrix to one-dimensional array
cnn_model.add(Flatten())

## building the hidden layers with the exact number of neurons according to the LeNet paper
cnn_model.add(Dense(units = 120 , activation = 'relu'))
cnn_model.add(Dense(units = 84 , activation = 'relu'))

## building the output layer 
cnn_model.add(Dense(units = 43 , activation = 'softmax'))

# compiling the model 
cnn_model.compile(loss = 'sparse_categorical_crossentropy' , optimizer = Adam(learning_rate = 0.001), metrics = ['accuracy'])

# training the model
history = cnn_model.fit(X_train_grey_norm, y_train, batch_size = 400 , epochs = 75 , verbose = 1  , validation_data = (X_valid_grey_norm, y_valid))