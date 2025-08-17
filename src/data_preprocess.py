import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_preprocess(input_path="data/iris.csv", output_train="data/train.csv", output_test="data/test.csv"):
    df = pd.read_csv(input_path)
    
    # train-test split
    train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['target'])
    
    train.to_csv(output_train, index=False)
    test.to_csv(output_test, index=False)
    print(f"Data split into {output_train} and {output_test}")

if __name__ == "__main__":
    load_and_preprocess()
