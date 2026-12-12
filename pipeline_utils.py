import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Custom transformer untuk rekayasa fitur dataset Prediksi Maintenance Kendaraan."""

    def __init__(self, reference_date=None):
        self.reference_date = reference_date

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy()

        ref_date = (
            pd.to_datetime(self.reference_date)
            if self.reference_date is not None
            else pd.Timestamp("2024-12-31")
        )

        # Konversi kolom tanggal
        if "Last_Service_Date" in df.columns:
            last_service = pd.to_datetime(df["Last_Service_Date"], errors="coerce")
            df["Days_Since_Service"] = (ref_date - last_service).dt.days.fillna(0)

        if "Warranty_Expiry_Date" in df.columns:
            warranty_expiry = pd.to_datetime(df["Warranty_Expiry_Date"], errors="coerce")
            df["Warranty_Days_Left"] = (warranty_expiry - ref_date).dt.days.fillna(0)

        # Hitung rasio penggunaan & masalah per servis
        if "Mileage" in df.columns and "Vehicle_Age" in df.columns:
            df["Mileage_per_Year"] = df["Mileage"] / np.maximum(df["Vehicle_Age"], 1)

        if "Reported_Issues" in df.columns and "Service_History" in df.columns:
            df["Issues_per_Service"] = df["Reported_Issues"] / (df["Service_History"] + 1)

        # Hapus kolom tanggal asli
        cols_to_drop = [
            col for col in ["Last_Service_Date", "Warranty_Expiry_Date"] if col in df.columns
        ]
        df = df.drop(columns=cols_to_drop)

        return df
