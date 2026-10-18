import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, columns, multiplier=1.5):
        self.columns = columns
        self.multiplier = multiplier

    def fit(self, X, y=None):
        missing_columns = [column for column in self.columns if column not in X.columns]
        if missing_columns:
            raise ValueError(
                f"IQRClipper is missing required columns during fit: {missing_columns}"
            )
        frame = X.loc[:, self.columns]
        frame = frame.astype(float)
        q1 = frame.quantile(0.25)
        q3 = frame.quantile(0.75)
        iqr = q3 - q1
        self.lower_bounds_ = q1 - self.multiplier * iqr
        self.upper_bounds_ = q3 + self.multiplier * iqr
        return self

    def transform(self, X):
        missing_columns = [column for column in self.columns if column not in X.columns]
        if missing_columns:
            raise ValueError(
                f"IQRClipper is missing required columns during transform: {missing_columns}"
            )
        transformed = X.copy()
        transformed = transformed.astype(
            {column: float for column in self.columns}
        )
        transformed.loc[:, self.columns] = transformed.loc[:, self.columns].clip(
            self.lower_bounds_,
            self.upper_bounds_,
            axis="columns",
        )
        return transformed

    def get_feature_names_out(self, input_features=None):
        return np.asarray(
            input_features if input_features is not None else self.columns,
            dtype=object,
        )
