import pandas as pd
import numpy as np
from sklearn.model_selection import KFold

dataframe = pd.read_csv('./content/DatasetGen.csv', encoding='latin1', sep=';')
x = dataframe.drop('Valor Plano', axis=1)
y = dataframe['Valor Plano']

# Método K-Fold

# Quando o "K" é igual ao número de amostras, ele vira Leave One Out

modelKfold = KFold(5, random_state=22, shuffle=True)

i = 1

for train_index, test_index in modelKfold.split(x):
    x_train, x_test = x.loc[train_index], x.loc[test_index]
    y_train, y_test = y.loc[train_index], y.loc[test_index]
    print('---------- Dados para Treino do K-fold {}----------'.format(i))
    print('x_train:')
    print(x_train)
    print('y_train:')
    print(y_train)
    print('x_test:')
    print(x_test)
    print('y_test:')
    print(y_test)
    i += 1