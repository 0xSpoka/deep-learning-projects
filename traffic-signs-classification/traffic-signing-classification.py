import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle

with open("./dataset/train.p", mode = 'rb') as training_data:
    train = pickle.load(training_data)
with open("./dataset/valid.p", mode = 'rb') as validation_data:
    valid = pickle.load(validation_data)
with open("./dataset/test.p", mode = 'rb') as testing_data:
    test = pickle.load(testing_data)


X_train , y_train = train['features'] , train['labels']
X_valid , y_valid = valid['features'] , valid['labels']
X_test , y_test = test['features'] , test['labels'] 