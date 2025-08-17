import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

def evaluate(test_path="data/test.csv", model_path="models/model.pkl"):
    df = pd.read_csv(test_path)
    X = df.drop("target", axis=1)
    y = df["target"]

    model = joblib.load(model_path)
    preds = model.predict(X)
    acc = accuracy_score(y, preds)

    print(f"Test Accuracy: {acc:.2f}")
    return acc

if __name__ == "__main__":
    evaluate()
