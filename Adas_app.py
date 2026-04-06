# app.py

import streamlit as st
import pandas as pd
import numpy as np

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# Title
st.title("🚀 AdaBoost ML App (Based on Your Project)")

st.write("Iris Dataset var AdaBoost model training")

# Load dataset (same as your code)
iris = load_iris()
X = iris.data
y = (iris.target == 0).astype(int)  # same logic

# Show dataset
df = pd.DataFrame(X, columns=iris.feature_names)
df["target"] = y

st.subheader("📊 Dataset Preview")
st.write(df.head())

# Sidebar parameters
st.sidebar.header("⚙️ Model Settings")

test_size = st.sidebar.slider("Test Size", 0.1, 0.5, 0.3)
n_estimators = st.sidebar.slider("n_estimators", 10, 200, 50)
learning_rate = st.sidebar.slider("learning_rate", 0.1, 2.0, 1.0)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42
)

# Train button
if st.button("Train Model"):

    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=42
    )

    model.fit(X_train, y_train)

    # Prediction
    y_pred = model.predict(X_test)

    # Accuracy
    acc = accuracy_score(y_test, y_pred)
    st.success(f"✅ Accuracy: {acc:.2f}")

    # Confusion Matrix
    st.subheader("📌 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    st.write(cm)

    # Feature Importance
    st.subheader("🔥 Feature Importance")
    importance = pd.DataFrame({
        "Feature": iris.feature_names,
        "Importance": model.feature_importances_
    }).sort_values(by="Importance", ascending=False)

    st.write(importance)
    st.bar_chart(importance.set_index("Feature"))

else:
    st.info("Click 'Train Model' to start")
