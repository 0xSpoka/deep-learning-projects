import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from keras.datasets import cifar10

import keras 

from keras.models import Sequential 
from keras.layers import Conv2D , MaxPooling2D , AveragePooling2D , Dense , Flatten , Dropout
from keras.optimizers import Adam
from keras.callbacks import TensorBoard

# loading and splitting the dataset
(X_train, y_train) , (X_test, y_test) = cifar10.load_data()

number_cat = 10

# data preparation
## converting the data to float format
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

## converting the target way to categorical values 
y_train  = keras.utils.to_categorical(y_train, number_cat)
y_test  = keras.utils.to_categorical(y_test, number_cat)

## normalizing the data ( values between 0 and 1)
X_train = X_train/255
X_test = X_test/255     

Input_shape = X_train.shape[1:]

# building the model  

cnn_model = Sequential()

## creating the first conventional layer
cnn_model.add(Conv2D(filters=32, kernel_size = (3,3), activation ='relu', input_shape = Input_shape))
cnn_model.add(Conv2D(filters=32, kernel_size = (3,3), activation = 'relu'))
cnn_model.add(MaxPooling2D(2,2))
cnn_model.add(Dropout(0.3))

## adding another conventional layer
cnn_model.add(Conv2D(filters=64, kernel_size = (3,3), activation ='relu'))
cnn_model.add(Conv2D(filters=64, kernel_size = (3,3), activation = 'relu'))
cnn_model.add(MaxPooling2D(2,2))
cnn_model.add(Dropout(0.2))

## flattening the feature map
cnn_model.add(Flatten())

## adding some hidden layers
cnn_model.add(Dense(units = 512 , activation = 'relu'))
cnn_model.add(Dense(units = 512 , activation = 'relu'))

## creating the output layer 
cnn_model.add(Dense(units = 10, activation = 'softmax'))

# training the model 
cnn_model.compile(loss = 'categorical_crossentropy', optimizer = keras.optimizers.RMSprop(learning_rate=0.001), metrics = ['accuracy'])
history = cnn_model.fit(X_train , y_train , batch_size = 32 , epochs = 50 , shuffle = True )

# evaluating the model using the test data
evaluation = cnn_model.evaluate (X_test , y_test)

# predicting some classes of the testdata
predicted_classes  = cnn_model.predict_classes(X_test)

# saving the model
import os 
directory = os.path.join(os.getcwd(), 'saved_models')

if not os.path.isdir(directory):
    os.makedirs(directory)

model_path = os.path.join(directory, 'keras_cifar10_trained_model.h5')
cnn_model.save(model_path)