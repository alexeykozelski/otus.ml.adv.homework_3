# Поиск по 3м сигмам
import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator
from scipy.spatial.distance import cdist
from sklearn.preprocessing import RobustScaler, StandardScaler

def outlier_std(data: pd.DataFrame, col: str, threshold:int =3) -> tuple:
    """
    Функция вычисляет аномалии по правилу 3x сигм для каждого значения числового признака, который содержится в признаке 'col' в data (DataFrame)

    Args: 
        data (DataFrame): DataFrame (pandas) для признаков которого выполняется расчет
        col (str): наименование признака (колонки) в DataFrame
        threshold (int): диапазон, по умолчанию равен 3x сигмы

    Returns:
        anomalies, up_bound, low_bound (tuple): 
        anomalies (Series): признак аномалии в привязке к внешней или нижней границе - маска для последующих вычислений по каждой точне
        up_bound (number): верхняя граница диапазона, вычесленная по правилу Nx сигм, где N = threshold 
        low_bound (number): нижняя граница диапазона, вычесленная по правилу Nx сигм, где N = threshold 
    """
    mean = data[col].mean()
    std = data[col].std()
    up_bound = mean + threshold * std
    low_bound = mean - threshold * std
    anomalies = pd.concat([data[col]>up_bound, data[col]<low_bound], axis=1).any(axis = 1)
    return anomalies, up_bound, low_bound

def get_column_outliers(data: pd.DataFrame, columns: pd.Index=None, function=outlier_std, threshold:int=3) -> tuple:
    """
    Эта функция предназначена для автоматизированного поиска выбросов (outliers) в числовых признаках data (DataFrame) и собирает результаты со всех колонок и возвращает их в удобном виде.

    Args: 
        data (DataFrame): DataFrame (pandas) для признаков которого выполняется расчет
        columns (pandas.Index): наименование признака (колонки) в DataFrame
        function (function): для вычисления отклонения для всех значений признака
        threshold (int): диапазон, по умолчанию равен 3x сигмы
    
    Returns:
        comparison_table (DataFrame): Сводный агрегат по всем признакам, отсортированный по % аномальных выбросов
        outliers (DataFrame): содержит детальную информацию по выявленным отклонениям по каждому из значений признаков в исходном DataFrame
    """
    columns = data.columns if columns is None else columns

    masks = {}
    statistics = []

    for column in columns:
        mask, upper, lower = function(data, column, threshold=threshold)
        masks[column] = mask
        count = int(mask.sum())

        statistics.append({
            "column": column,
            "upper_bound": upper,
            "lower_bound": lower,
            "anomalies_count": count,
            "anomalies_percentage": (100 * mask.mean()),
        })

    comparison_table = pd.DataFrame(statistics).set_index("column").sort_values(
            "anomalies_percentage",
            ascending=False,
        )

    outliers = pd.DataFrame(masks, index=data.index).any(axis=1).rename("is_outlier")

    return comparison_table, outliers


def anomalies_report(outliers: pd.DataFrame):
    """
    Функция формирует сводный отчет о выявленных аномалиях в исходном DataFrame

    Args: 
    outliers (DataFrame): содержит детальную информацию по выявленным отклонениям по каждому из значений признаков в исходном DataFrame

    Returns:
    """
    print("Total number of outliers: {}\nPercentage of outliers:   {:.2f}%".format(
            sum(outliers), 100*sum(outliers)/len(outliers)))

class DistanceOutliers(BaseEstimator):
    """
    -----------
    Parameters:

    - metric: string, default - euclidean
        metric to use for distance calculation (see scipy.spatial.distance.cdist)

    - percentile: float in range [0, 100]
        hyperparameter which sets the threshold for anomalies
    """
    def __init__(self, metric='euclidean', percentile=90):
        self.metric = metric
        self.percentile = percentile

    def fit(self, X):
        self.centroid = np.mean(scaled_data, axis=0).values[np.newaxis, :] # type: ignore
        distances_train = cdist(self.centroid, X, metric=self.metric).reshape(-1) #Евклидова метрика
        self.threshold = np.percentile(distances_train, self.percentile)

    def predict(self, X):
        distances = cdist(self.centroid, X, metric=self.metric).reshape(-1)
        predictions = (distances > self.threshold).astype(int)
        return predictions