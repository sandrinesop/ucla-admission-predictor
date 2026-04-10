import logging
import os
import joblib
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def convert_target(df: pd.DataFrame,
                   target_col: str = 'Admit_Chance',
                   threshold: float = 0.8) -> pd.DataFrame:
    
    df = df.copy()
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found.")

    df[target_col] = (df[target_col] >= threshold).astype(int)
    admitted = df[target_col].sum()
    logger.info(
        f"Target converted: {admitted} admitted ({admitted/len(df)*100:.1f}%)"
    )
    return df


def drop_unnecessary_columns(df: pd.DataFrame,
                              cols: list = None) -> pd.DataFrame:
    
    if cols is None:
        cols = ['Serial_No']
    cols_to_drop = [c for c in cols if c in df.columns]
    df = df.drop(cols_to_drop, axis=1)
    logger.info(f"Dropped columns: {cols_to_drop}")
    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
   
    df = df.copy()

    # Convert to categorical type before encoding
    for col in ['University_Rating', 'Research']:
        if col in df.columns:
            df[col] = df[col].astype('object')

    # One-hot encode — target column is numeric so it won't be encoded
    df = pd.get_dummies(df, columns=['University_Rating', 'Research'],
                        dtype=int)
    logger.info(f"Encoding complete. Shape: {df.shape}")
    return df


def split_features_target(df: pd.DataFrame,
                           target_col: str = 'Admit_Chance'):
    
    x = df.drop(target_col, axis=1)
    y = df[target_col]
    logger.info(f"Features: {x.shape[1]} columns, Target: {target_col}")
    return x, y, x.columns.tolist()


def scale_features(xtrain, xtest,
                   scaler_path: str = "models/scaler.pkl"):
    
    scaler = MinMaxScaler()
    xtrain_scaled = scaler.fit_transform(xtrain)
    xtest_scaled = scaler.transform(xtest)

    os.makedirs(os.path.dirname(scaler_path), exist_ok=True)
    joblib.dump(scaler, scaler_path)
    logger.info(f"Scaler saved to {scaler_path}")
    return xtrain_scaled, xtest_scaled


def preprocess_pipeline(filepath: str,
                        threshold: float = 0.8,
                        test_size: float = 0.2):
   
    from src.data_loader import load_data

    df = load_data(filepath)
    df = convert_target(df, threshold=threshold)
    df = drop_unnecessary_columns(df)
    df = encode_features(df)

    x, y, feature_cols = split_features_target(df)

    xtrain, xtest, ytrain, ytest = train_test_split(
        x, y, test_size=test_size, random_state=123, stratify=y
    )

    xtrain_scaled, xtest_scaled = scale_features(xtrain, xtest)

    logger.info("Preprocessing pipeline complete.")
    return xtrain_scaled, xtest_scaled, ytrain, ytest, feature_cols