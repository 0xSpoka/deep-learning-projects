import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

from sklearn.utils import shuffle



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