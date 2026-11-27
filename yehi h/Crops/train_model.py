"""Retrain the crop model and write model.pkl + minmaxscaler.pkl next to this file.
Run with the same scikit-learn version that app.py will use:  python train_model.py
"""
import pickle
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

HERE = Path(__file__).resolve().parent
CROPS = ["rice","maize","jute","cotton","coconut","papaya","orange","apple","muskmelon",
         "watermelon","grapes","mango","banana","pomegranate","lentil","blackgram",
         "mungbean","mothbeans","pigeonpeas","kidneybeans","chickpea","coffee"]
df = pd.read_csv(HERE / "Crop_recommendation.csv")
X = df.drop(columns="label")
y = df["label"].map({c: i + 1 for i, c in enumerate(CROPS)})

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
ms = MinMaxScaler().fit(X_train.values)            # fit on training data only
rfc = RandomForestClassifier(n_estimators=200, random_state=42).fit(ms.transform(X_train.values), y_train)
print("test accuracy:", accuracy_score(y_test, rfc.predict(ms.transform(X_test.values))))
print("scaler samples seen:", ms.n_samples_seen_)

with open(HERE / "model.pkl", "wb") as f: pickle.dump(rfc, f)
with open(HERE / "minmaxscaler.pkl", "wb") as f: pickle.dump(ms, f)
