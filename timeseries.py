import pandas as pd
import numpy as np
import plotly.graph_objects as go
from sklearn.model_selection import TimeSeriesSplit

dataframe = pd.read_csv('./content/DatasetGen2.csv', sep=';')

modelTimeSeries = TimeSeriesSplit(n_splits=3)

for train_index, test_index in modelTimeSeries.split(dataframe):
    dataframe.loc[train_index]
    dataframe.loc[test_index]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dataframe.Datetime, y=dataframe.Temperatura, mode='lines', name='Temperatura_Total'))
    fig.add_trace(go.Scatter(x=dataframe.loc[train_index].Datetime, y=dataframe.loc[train_index].Temperatura, mode='lines', name='Temperatura_Treino'))
    fig.add_trace(go.Scatter(x=dataframe.loc[test_index].Datetime, y=dataframe.loc[test_index].Temperatura, mode='lines', name='Temperatura_Treino'))
    fig.show()