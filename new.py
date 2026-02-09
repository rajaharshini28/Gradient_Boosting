import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn import tree

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ------------------ PAGE SETUP ------------------
st.set_page_config(page_title="Decision Tree – Pre and Post Pruning", layout="wide")
st.title("🏠 California Housing – Decision Tree (Pre and Post Pruning)")

# ------------------ FILE UPLOAD ------------------
file = st.sidebar.file_uploader("Upload housing.csv", type="csv")

if file:
    df = pd.read_csv(file)

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    # ------------------ FEATURES & TARGET ------------------
    X = df.drop(columns="median_house_value")
    y = df["median_house_value"]

    # Separate categorical & numerical columns
    cat_cols = X.select_dtypes(include=["object"]).columns
    num_cols = X.select_dtypes(exclude=["object"]).columns

    # ------------------ PREPROCESSOR ------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", "passthrough", num_cols)
        ]
    )

    # ------------------ TRAIN TEST SPLIT ------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ------------------ SIDEBAR OPTIONS ------------------
    st.sidebar.header("Model Options")
    option = st.sidebar.selectbox(
        "Select Mode",
        ["Pre-Pruning", "Post-Pruning"]
    )

    # =====================================================
    # PRE-PRUNING
    # =====================================================
    if option == "Pre-Pruning":
        st.subheader("Pre-Pruning (Before Training)")

        max_depth = st.sidebar.slider("Max Depth", 1, 20, 5)
        min_samples_split = st.sidebar.slider("Min Samples Split", 2, 20, 2)

        model = Pipeline([
            ("preprocess", preprocessor),
            ("regressor", DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42
            ))
        ])

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.write("R² Score:", r2_score(y_test, y_pred))
        st.write("RMSE:", (mean_squared_error(y_test, y_pred)) ** 0.5)
        st.write("MAE:", mean_absolute_error(y_test, y_pred))

        # ------------------ TREE VISUALIZATION ------------------
        st.subheader("Decision Tree Visualization (Depth = 3)")

        # Fit encoded data separately for visualization
        X_train_enc = preprocessor.fit_transform(X_train)
        viz_model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            random_state=42
        )
        viz_model.fit(X_train_enc, y_train)

        fig, ax = plt.subplots(figsize=(20, 10))
        tree.plot_tree(
            viz_model,
            filled=True,
            max_depth=3,
            ax=ax
        )
        st.pyplot(fig)

    # =====================================================
    # POST-PRUNING
    # =====================================================
    elif option == "Post-Pruning":
        st.subheader("Post-Pruning (Cost Complexity Pruning)")

        # Encode training data for pruning path
        X_train_enc = preprocessor.fit_transform(X_train)

        base_model = DecisionTreeRegressor(random_state=42)
        path = base_model.cost_complexity_pruning_path(X_train_enc, y_train)

        ccp_alpha = st.sidebar.slider(
            "ccp_alpha",
            float(path.ccp_alphas.min()),
            float(path.ccp_alphas.max()),
            step=0.0005
        )

        model = Pipeline([
            ("preprocess", preprocessor),
            ("regressor", DecisionTreeRegressor(
                random_state=42,
                ccp_alpha=ccp_alpha
            ))
        ])

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        st.write("R² Score:", r2_score(y_test, y_pred))
        st.write("RMSE:", (mean_squared_error(y_test, y_pred)) ** 0.5)
        st.write("MAE:", mean_absolute_error(y_test, y_pred))

        # ------------------ TREE VISUALIZATION ------------------
        st.subheader("Decision Tree Visualization (Depth = 3)")

        viz_model = DecisionTreeRegressor(
            random_state=42,
            ccp_alpha=ccp_alpha
        )
        viz_model.fit(X_train_enc, y_train)

        fig, ax = plt.subplots(figsize=(20, 10))
        tree.plot_tree(
            viz_model,
            filled=True,
            max_depth=3,
            ax=ax
        )
        st.pyplot(fig)

else:
    st.info("📂 Please upload the housing.csv file to begin.")
