# Доступные из пакета функции
from .datanomaly import outlier_std
from .datanomaly import get_column_outliers
from .datanomaly import anomalies_report
from .datanomaly import DistanceOutliers

# Cписок публичных объектов
__all__ = [
            'outlier_std',
            'get_column_outliers',
            'anomalies_report',
            'DistanceOutliers'
           ]
# Версия пакета
__version__ = "0.1.0"