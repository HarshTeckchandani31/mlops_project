# save_iris.py
from sklearn.datasets import load_iris
import pandas as pd

iris = load_iris(as_frame=True)
df = iris.frame
df.to_csv("data/iris.csv", index=False)
print("Iris dataset saved at data/iris.csv")
