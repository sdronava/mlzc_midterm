#!/usr/bin/env python

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline

from sklearn.ensemble import RandomForestClassifier

#Model Serialization
import pickle



def convert_categorical_to_lower(df, categorical):
    for c in categorical:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].str.lower()
    return df

def print_col_stats(df):
    for col in df.columns:
        print(col)
        print(df[col].unique()[:5])
        print(df[col].nunique())
        print()


#Load
def load_dataset():
    df = pd.read_csv('./heart.csv')

    #clean
    df.columns = df.columns.str.lower().str.replace(' ', '_')

    #clean based on EDA
    #Make FastingBS categorical
    fastingbs_values = {
        0: 'low',
        1: 'high'
    }
    df.fastingbs = df.fastingbs.map(fastingbs_values)

    #Cholesterol - see '0' for a number of values. Updating it with 'mean' value.
    df.loc[df['cholesterol'] == 0, 'cholesterol'] = int(df[df['cholesterol'] != 0].cholesterol.mean())


    #Set up categorical, numerical and target
    categorical =  list(df.dtypes[df.dtypes == 'object'].index)
    numerical = ['age', 'restingbp', 'cholesterol', 'maxhr', 'oldpeak']
    target = 'heartdisease'

    #Convert all categorical values to lower case
    df = convert_categorical_to_lower(df, categorical)

    return df

def train_model(df):
    categorical =  list(df.dtypes[df.dtypes == 'object'].index)
    numerical = ['age', 'restingbp', 'cholesterol', 'maxhr', 'oldpeak']
    target = 'heartdisease'

    y_train = df[target]
    train_dict = df[categorical + numerical].to_dict(orient='records')

    pipeline = make_pipeline(
        DictVectorizer(),
        RandomForestClassifier(
            n_estimators=130,
            max_depth=15,
            min_samples_leaf=1,
            random_state=1
        )
    )

    pipeline.fit(train_dict, y_train)
    return pipeline

def save_model(pipeline, output_file):
    with open(output_file, 'wb') as f_out:
        pickle.dump(pipeline, f_out)

def split_and_create_model_data(df, target):
    df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)

    df_train = df_train.reset_index(drop=True)
    df_val = df_val.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    y_train = df_train[target].values
    y_val = df_val[target].values
    y_test = df_test[target].values

    del df_train[target]
    del df_val[target]
    del df_test[target]

    df_full_train = df_full_train.reset_index(drop=True)

    print('Lengths: train:', len(df_train), ' val:', len(df_val), ' test:', len(df_test), ' full_train:', len(df_full_train))
    return df_full_train, df_train, df_val, df_test, y_train, y_val, y_test


# In[8]:


# #full_train round
# df = load_dataset()
# categorical =  list(df.dtypes[df.dtypes == 'object'].index)
# numerical = ['age', 'restingbp', 'cholesterol', 'maxhr', 'oldpeak']
# target = 'heartdisease'
# df_full_train, df_train, df_val, df_test, y_train, y_val, y_test = split_and_create_model_data(df, target)
# pipeline = train_model(df_full_train)
# test_dicts = df_test.to_dict(orient='records')
# y_test_pred = pipeline.predict(test_dicts)
# roc_auc_score(y_test, y_test_pred)



df = load_dataset()
pipeline = train_model(df)
save_model(pipeline, 'model.bin')

print('Model saved to model.bin')




