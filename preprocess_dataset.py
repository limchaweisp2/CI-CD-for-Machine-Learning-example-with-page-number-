import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# Source: "Model training with GitHub Actions" PDF, Page 4
def target_encode_categorical_features(df, categorical_columns, target_column):
    encoded_data = df.copy()
    for col in categorical_columns:
        encoding_map = df.groupby(col)[target_column].mean().to_dict()
        encoded_data[col] = encoded_data[col].map(encoding_map)
    return encoded_data

# Source: "Model training with GitHub Actions" PDF, Page 5
def impute_and_scale_data(df_features):
    imputer = SimpleImputer(strategy="mean")
    X_preprocessed = imputer.fit_transform(df_features.values)
    scaler = StandardScaler()
    X_preprocessed = scaler.fit_transform(X_preprocessed)
    return pd.DataFrame(X_preprocessed, columns=df_features.columns)

if __name__ == "__main__":
    # Logic inferred from "Versioning datasets..." PDF Page 40 dvc.yaml
    df = pd.read_csv("data/weather.csv")

    # Simple preprocessing for the dummy data context
    df['RainToday'] = df['RainToday'].map({'Yes': 1, 'No': 0})

    # Select features (simplified for demo)
    features = ['MinTemp', 'MaxTemp', 'WindGustSpeed']
    target = 'RainToday'

    X = impute_and_scale_data(df[features])
    X[target] = df[target]

    X.to_csv("processed_data.csv", index=False)
    print("Data preprocessed and saved to processed_data.csv")
