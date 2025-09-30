import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

dataframe = pd.read_csv('./content/DatasetGen.csv', encoding='latin1', sep=';')
x = dataframe.drop('Valor Plano', axis=1)
y = dataframe['Valor Plano']

# Método Holdout (Train Test Split)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=1, stratify=x.Sexo)

print(x_test)
