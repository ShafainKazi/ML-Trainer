from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import io
import matplotlib.pyplot as plt



# Streamlit page config
st.set_page_config(page_title="ML Model Trainer", layout="centered")
st.title("ML Model Trainer & Predictor")
st.write("Upload your dataset to train a model and make predictions.")

# Upload CSV file
uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])


# Detect file removal and reset state
if 'last_file_name' in st.session_state and uploaded_file is None:
    st.session_state.clear()
    st.rerun()


if uploaded_file is not None:
    try:
        if 'last_file_name' not in st.session_state or st.session_state.last_file_name != uploaded_file.name:
            st.session_state.trained = False
            st.session_state.last_file_name = uploaded_file.name

        df = pd.read_csv(uploaded_file)
        st.success("File uploaded successfully!")
        st.subheader("Dataset Preview")
        st.dataframe(df.head(), use_container_width=True)

        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

        if numeric_cols:
            # Correlation matrix
            st.subheader("Correlation Matrix")
            st.markdown("Select features to visualize their relationships (not used for model training)")
            correlation_features = st.multiselect(
                "Select numeric features for correlation matrix (optional):",
                options=numeric_cols
            )
            corr_df = df[correlation_features].corr() if correlation_features else df[numeric_cols].corr()
            
            st.dataframe(corr_df.style.background_gradient(cmap='RdYlGn', vmin = -1, vmax = 1), use_container_width=True)



            # Show Visualization for Single Predictor
            st.subheader("Scatter Plot Visualizer")
            st.markdown("Select two numeric features to visualize their relationship. This is helpful for understanding linearity, spread, and possible curve fits.")

            x_axis = st.selectbox("Select X-axis feature:", options=numeric_cols, key="scatter_x")
            y_axis = st.selectbox("Select Y-axis feature:", options=[col for col in numeric_cols if col != x_axis], key="scatter_y")
            

            # Plotting
            fig, ax = plt.subplots()
            ax.scatter(df[x_axis], df[y_axis], color='dodgerblue', alpha=0.7)
            ax.set_xlabel(x_axis)
            ax.set_ylabel(y_axis)
            ax.set_title(f"{y_axis} vs {x_axis}")
            st.pyplot(fig)

            # Model config
            st.subheader("Model Input Variables")
            model_type = st.radio(
                "Select a regression model:",
                options=["Simple Linear Regression (SLR)", "Multiple Linear Regression (MLR)", "Polynomial Regression (PLR)"]
            )

            max_select = 1 if model_type.startswith("Simple") else len(numeric_cols) - 1

            predictor_features = st.multiselect(
                "Select Predictor Variable(s) (X):",
                options=numeric_cols,
                max_selections=max_select,
                help="These features will be used to train the model."
            )

            target_column = st.selectbox(
                "Select Target Variable (Y):",
                options=[col for col in numeric_cols if col not in predictor_features],
                help="The model will try to predict this value."
            )


            if model_type.startswith("Polynomial"):
                            degree = st.slider("Choose Polynomial Degree", 2, 5, 2)
                            poly = PolynomialFeatures(degree=degree,include_bias=False)
            

                            st.session_state.degree = degree
                            
                            


            t_size = st.number_input(f"Input value for Test size", value=0.0, format="%.2f")
            random_seed = st.number_input("Random Seed for Reproducibility", value=42, step=1)



            # Train Model
            if st.button("Train Model"):
                if not predictor_features:
                    st.warning("Please select at least one predictor variable (X).")
                elif not target_column:
                    st.warning("Please select a target variable (Y).")
                else:
                    try:
                        X = df[predictor_features]
                        y = df[target_column]

                        if model_type.startswith("Simple"):
                            X = X.iloc[:, :1]
                            

                        if model_type.startswith("Polynomial"):
                            X_transformed = poly.fit_transform(X)
                        else:
                            poly = None
                            X_transformed = X

                        


                        X_train, X_test, y_train, y_test = train_test_split(X_transformed,y,test_size=t_size,random_state=random_seed)
                        
                        
                        model = LinearRegression()
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)

                        r2 = r2_score(y_test, y_pred)
                        mae = mean_absolute_error(y_test, y_pred)
                        mse = mean_squared_error(y_test, y_pred)
                        rmse = np.sqrt(mse)

                        st.session_state.model = model
                        
                        st.session_state.model_type = model_type
                        st.session_state.predictor_features = predictor_features
                        st.session_state.target_column = target_column
                        st.session_state.trained = True
                        st.session_state.r2 = r2
                        st.session_state.mae = mae
                        st.session_state.mse = mse
                        st.session_state.rmse = rmse
                        st.session_state.poly = poly

                       

                    except Exception as e:
                        st.error(f"Error during model training: {str(e)}")

            if st.session_state.get("trained", False):
                st.success("Model Trained Successfully!")
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("R² Score", round(st.session_state.r2, 4))
                col2.metric("MAE", round(st.session_state.mae, 4))
                col3.metric("MSE", round(st.session_state.mse, 4))
                col4.metric("RMSE", round(st.session_state.rmse, 4))

                
                with st.expander("Model Coefficients"):

                    model = st.session_state.model
                    poly = st.session_state.get("poly", None)

                    if poly:
                        feature_names = st.session_state.poly.get_feature_names_out(predictor_features)
                        st.write("Polynomial Features:", feature_names)
                        st.write(f"Intercept: {model.intercept_}")
                        st.write(f"Coefficients: {(model.coef_).tolist()}")
                    
                    else:

                        
                        st.write(f"Intercept: {model.intercept_}")
                        st.write(f"Coefficients: {model.coef_}")

                buffer = io.BytesIO()
                joblib.dump(st.session_state.model, buffer)
                buffer.seek(0)

                st.download_button(
                    label="Download Trained Model (.pkl)",
                    data=buffer,
                    file_name="trained_model.pkl",
                    mime="application/octet-stream"
                )

            # Predict Single Entry
            st.subheader("Make a Prediction")
            if 'model' in st.session_state and 'predictor_features' in st.session_state:
                model = st.session_state.model
                predictor_features = st.session_state.predictor_features
                target_column = st.session_state.target_column
                model_type = st.session_state.get("model_type", "")
                poly = st.session_state.get("poly", None)

                st.markdown("Enter the values for the features used in training:")
                input_data = []
                for feature in predictor_features:
                    val = st.number_input(f"Input value for '{feature}'", value=0.0, format="%.4f")
                    input_data.append(val)

                if st.button("Predict"):
                    try:
                        input_df = pd.DataFrame([input_data], columns=predictor_features)

                        if model_type.startswith("Polynomial") and poly:
                            input_transformed = poly.transform(input_df)
                        else:
                            input_transformed = input_df

                        prediction = model.predict(input_transformed)[0]
                        st.success(f"Predicted `{target_column}` value: {round(prediction, 4)}")
                    except Exception as e:
                        st.error(f"Prediction failed: {e}")

            
                
        else:
            st.warning("No numeric columns found in the dataset.")
    except Exception as e:
        st.error(f"Failed to read the uploaded file: {str(e)}")

     
else:
    st.info("Please upload a CSV file to begin.")


if st.button("Reset Model & State"):
        st.session_state.clear()
        st.rerun()



st.markdown("Copyright © 2025 Muhammad Shafain Kazi. All rights reserved.")



