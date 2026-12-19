import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from keras.datasets import cifar10

import keras 


# loading and splitting the dataset
(X_train, y_train) , (X_test, y_test) = cifar10.load_data()

number_cat = 10

# data preparation
## converting the data to float format
X_train = X_train.astype('float32')
X_test = X_test.astype('float32')

## converting the target way to categorical values 
y_train  = keras.utils.to_categorical(y_train, number_cat)