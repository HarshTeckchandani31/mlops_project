import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

def train(train_path="data/train.csv", model_out="models/model.pkl"):
    # Load data
    df = pd.read_csv(train_path)
    X = df.drop("target", axis=1)
    y = df["target"]

    # Train model
    model = LogisticRegression(max_iter=200)
    
    with mlflow.start_run():
        model.fit(X, y)
        preds = model.predict(X)
        acc = accuracy_score(y, preds)

        # log metric & model
        mlflow.log_metric("train_accuracy", acc)
        mlflow.sklearn.log_model(model, "log_reg_model")

        joblib.dump(model, model_out)
        print(f"Model trained with accuracy {acc:.2f} and saved to {model_out}")

if __name__ == "__main__":
    train()
