import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# Create dummy dataset
data = pd.DataFrame({
    "hr": np.random.randint(60,140,500),
    "temp": np.random.uniform(36,40,500),
    "spo2": np.random.randint(85,100,500),
    "bp": np.random.randint(90,170,500),
    "resp": np.random.randint(12,35,500),
    "age": np.random.randint(20,90,500),
    "wbc": np.random.randint(4,18,500),
    "lactate": np.random.uniform(0.5,6,500)
})

# Sepsis label
data["sepsis"] = (
    (data["hr"] > 110) |
    (data["temp"] > 38) |
    (data["spo2"] < 92) |
    (data["lactate"] > 2)
).astype(int)

X = data.drop("sepsis",axis=1)
y = data["sepsis"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

model = RandomForestClassifier()
model.fit(X_train,y_train)

pickle.dump(model,open("sepsis_model.pkl","wb"))

print("Model trained and saved!")