import streamlit as st
import pandas as pd
import numpy as np
import base64
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import joblib

# Set page configuration
st.set_page_config(
    page_title="Smart ML Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state variables
if 'data' not in st.session_state:
    st.session_state.data = None
if 'target' not in st.session_state:
    st.session_state.target = None
if 'df_preprocessed' not in st.session_state:
    st.session_state.df_preprocessed = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'best_model' not in st.session_state:
    st.session_state.best_model = None
if 'model_leaderboard' not in st.session_state:
    st.session_state.model_leaderboard = {}
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None
if 'prediction_output' not in st.session_state:
    st.session_state.prediction_output = None
if 'feature_importances' not in st.session_state:
    st.session_state.feature_importances = None
if 'le' not in st.session_state:
    st.session_state.le = None
    
def get_dataset_download_link(df, filename):
    """Generates a link for downloading a dataframe."""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    return f'<a href="data:file/csv;base64,{b64}" download="{filename}">Download {filename}</a>'

def get_model_download_link(model, filename):
    """Generates a link for downloading a pickled model."""
    pickle_file = BytesIO()
    joblib.dump(model, pickle_file)
    pickle_file.seek(0)
    b64 = base64.b64encode(pickle_file.read()).decode()
    return f'<a href="data:application/octet-stream;base64,{b64}" download="{filename}">Download {filename}</a>'

def get_preprocessor_pipeline(X):
    """Creates and returns a preprocessing pipeline based on the feature data."""
    numerical_features = X.select_dtypes(include=np.number).columns.tolist()
    categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

    numerical_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ],
        remainder='passthrough'
    )
    
    return preprocessor, numerical_features, categorical_features

def get_model_pipeline(preprocessor, model_name, model):
    """Creates a full pipeline with preprocessor and model."""
    return Pipeline(steps=[('preprocessor', preprocessor),
                           ('classifier', model)])

def train_and_evaluate_model(X_train, X_test, y_train, y_test, model_name, model):
    """Trains a single model and returns its evaluation metrics and the trained pipeline."""
    try:
        pipeline = get_model_pipeline(st.session_state.pipeline, model_name, model)
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        
        # Calculate metrics
        metrics = {
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
            'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
        }
        
        # Handle ROC-AUC separately for binary classification
        if len(np.unique(y_train)) == 2:
            y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics['ROC-AUC'] = roc_auc_score(y_test, y_pred_proba)
        
        return pipeline, metrics, y_pred
    except Exception as e:
        st.error(f"Error training {model_name}: {e}")
        return None, {}, None

def get_feature_importances(pipeline, feature_names):
    """Extracts feature importance from tree-based models or coefficients from linear models."""
    model = pipeline.named_steps['classifier']
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        return pd.DataFrame({'feature': feature_names, 'importance': importances}).sort_values('importance', ascending=False)
    elif hasattr(model, 'coef_'):
        # For linear models, use absolute coefficients
        coef = model.coef_
        if coef.ndim > 1:
            coef = np.abs(coef).mean(axis=0)
        return pd.DataFrame({'feature': feature_names, 'importance': np.abs(coef)}).sort_values('importance', ascending=False)
    return None

# Sidebar navigation
st.sidebar.title("Smart ML Studio")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigation", ["1. Upload Data", "2. Data Exploration", "3. Train Model", "4. Evaluate", "5. Predict", "6. Download Files"])

st.sidebar.markdown("---")
st.sidebar.info("Upload your CSV file and follow the steps to build, train, and evaluate a machine learning model.")

# --- Page 1: Upload Data ---
if page == "1. Upload Data":
    st.title("Step 1: Upload Your Dataset")
    st.write("Please upload a CSV file to begin the process.")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file is not None:
        # Clear session state to prevent stale data issues
        st.session_state.clear()
        
        try:
            df = pd.read_csv(uploaded_file)
            st.session_state.data = df
            st.success("File uploaded successfully! ")
            st.write("### First 5 rows of your data:")
            st.write(df.head())
            
            # Automatic target detection
            numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
            text_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
            
            potential_targets = []
            for col in text_cols:
                if df[col].nunique() <= 10: # Heuristic for classification
                    potential_targets.append(col)
            
            # Use the first potential target if available, otherwise default to the first column
            if potential_targets:
                st.info(f"Potential target column(s) detected: {', '.join(potential_targets)}")
                default_target = potential_targets[0]
            else:
                default_target = df.columns[0]
            
            target_col = st.selectbox(
                "Select the target column for prediction:", 
                df.columns.tolist(), 
                index=df.columns.get_loc(default_target)
            )

            if st.button("Set Target and Proceed"):
                st.session_state.target = target_col
                st.success(f"Dataset loaded and '{target_col}' set as the target column. You can now proceed to the next steps using the sidebar.")
        except Exception as e:
            st.error(f"An error occurred while reading the file: {e}")

# --- Page 2: Data Exploration ---
elif page == "2. Data Exploration":
    st.title("Step 2: Data Exploration")
    
    if st.session_state.data is None:
        st.warning("Please upload a dataset first in the 'Upload Data' step.")
    else:
        df = st.session_state.data.copy()
        
        # Replace inf values with NaN for plotting compatibility
        df.replace([np.inf, -np.inf], np.nan, inplace=True)

        st.subheader("Dataset Overview")
        st.write(f"**Number of rows:** {df.shape[0]}")
        st.write(f"**Number of columns:** {df.shape[1]}")
        st.write("---")

        st.subheader("Summary Statistics")
        st.write(df.describe(include='all'))
        st.write("---")

        st.subheader("Missing Values")
        missing_count = df.isnull().sum()
        missing_percent = (df.isnull().sum() / len(df)) * 100
        missing_df = pd.DataFrame({'Missing Count': missing_count, 'Missing %': missing_percent}).sort_values(by='Missing Count', ascending=False)
        st.write(missing_df[missing_df['Missing Count'] > 0])
        st.write("---")
        
        st.subheader("Feature Correlations")
        
        # Select only numerical features for correlation plot
        numeric_df = df.select_dtypes(include=np.number)
        
        if not numeric_df.empty and len(numeric_df.columns) > 1:
            try:
                corr_matrix = numeric_df.corr()
                plt.figure(figsize=(10, 8))
                sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
                plt.title("Correlation Matrix of Numerical Features")
                st.pyplot(plt)
            except Exception as e:
                st.warning(f"Could not generate correlation plot: {e}")
        else:
            st.info("Not enough numerical features to display a correlation plot.")
        st.write("---")

        st.subheader("Data Visualizations")
        
        if st.checkbox("Show histograms for numerical features"):
            numeric_features = df.select_dtypes(include=np.number).columns.tolist()
            for col in numeric_features:
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.histplot(df[col], kde=True, ax=ax)
                ax.set_title(f'Histogram of {col}')
                st.pyplot(fig)
        
        if st.checkbox("Show bar plots for categorical features"):
            categorical_features = df.select_dtypes(exclude=np.number).columns.tolist()
            for col in categorical_features:
                fig, ax = plt.subplots(figsize=(8, 5))
                df[col].value_counts().plot(kind='bar', ax=ax)
                ax.set_title(f'Bar plot of {col}')
                st.pyplot(fig)

# --- Page 3: Train Model ---
elif page == "3. Train Model":
    st.title("Step 3: AutoML Training")

    if st.session_state.data is None or st.session_state.target is None:
        st.warning("Please upload a dataset and select a target column first.")
    else:
        st.info(f"Target column: **{st.session_state.target}**")
        
        if st.button("Start AutoML Training"):
            # A check to ensure a valid target column is selected
            if st.session_state.target not in st.session_state.data.columns:
                st.error("Invalid target column selected. Please go back to the 'Upload Data' step and select a valid column from your dataset.")
                st.stop()
            
            with st.spinner("Preparing data and training models..."):
                df = st.session_state.data.copy()
                
                # Drop rows with any missing target values
                df.dropna(subset=[st.session_state.target], inplace=True)
                
                # Handle remaining missing values (simple fill)
                for col in df.columns:
                    if df[col].isnull().sum() > 0:
                        if df[col].dtype == 'object':
                            df[col].fillna(df[col].mode()[0], inplace=True)
                        else:
                            df[col].fillna(df[col].mean(), inplace=True)
                
                # Cleaned dataset to download
                st.session_state.df_preprocessed = df
                
                X = df.drop(columns=[st.session_state.target])
                y = df[st.session_state.target]
                
                # Label encode target if it's not numeric
                if y.dtype == 'object':
                    le = LabelEncoder()
                    y = le.fit_transform(y)
                    st.session_state.le = le
                
                st.session_state.X_train, st.session_state.X_test, st.session_state.y_train, st.session_state.y_test = train_test_split(X, y, test_size=0.2, random_state=42)

                # Get preprocessor pipeline and feature names
                preprocessor, _, _ = get_preprocessor_pipeline(X)
                st.session_state.pipeline = preprocessor
                
                # Define models to train
                models = {
                    "Logistic Regression": LogisticRegression(max_iter=1000),
                    "Random Forest": RandomForestClassifier(),
                    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
                    "LightGBM": LGBMClassifier(),
                    "SVM": SVC(probability=True),
                    "Neural Network": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=500)
                }

                leaderboard = {}
                best_model_name = ""
                best_score = -1

                for name, model in models.items():
                    st.info(f"Training {name}...")
                    pipeline, metrics, _ = train_and_evaluate_model(
                        st.session_state.X_train,
                        st.session_state.X_test,
                        st.session_state.y_train,
                        st.session_state.y_test,
                        name,
                        model
                    )
                    
                    if pipeline:
                        leaderboard[name] = {'pipeline': pipeline, 'metrics': metrics}
                        st.success(f"{name} trained. Accuracy: {metrics.get('Accuracy', 0.0):.4f}")
                        
                        # Select best model based on F1-Score
                        score = metrics.get('F1-Score', 0.0)
                        if score > best_score:
                            best_score = score
                            best_model_name = name
                            st.session_state.best_model = pipeline
                
                st.session_state.model_leaderboard = leaderboard
                
                # Get feature importance for the best model
                if st.session_state.best_model:
                    try:
                        feature_names = st.session_state.best_model.named_steps['preprocessor'].get_feature_names_out()
                        st.session_state.feature_importances = get_feature_importances(st.session_state.best_model, feature_names)
                    except Exception as e:
                        st.warning(f"Could not get feature importances: {e}")
                
                if best_model_name:
                    st.success(f"Training complete. **{best_model_name}** is the best model based on F1-Score.")
                else:
                    st.error("No models were successfully trained.")
            
# --- Page 4: Evaluate ---
elif page == "4. Evaluate":
    st.title("Step 4: Model Evaluation")
    
    if st.session_state.best_model is None or not st.session_state.model_leaderboard:
        st.warning("Please train a model first in the 'Train Model' step.")
    else:
        st.subheader("Model Leaderboard")
        leaderboard_df = pd.DataFrame.from_dict({
            name: {k: f"{v:.4f}" for k, v in data['metrics'].items()}
            for name, data in st.session_state.model_leaderboard.items()
        }, orient='index')
        st.table(leaderboard_df.sort_values(by='F1-Score', ascending=False))
        
        st.markdown("---")
        
        st.subheader("Best Model Evaluation Dashboard")
        best_model_name = [name for name, data in st.session_state.model_leaderboard.items() if data['pipeline'] == st.session_state.best_model][0]
        st.write(f"Best Model: **{best_model_name}**")
        
        # Get predictions for the best model
        y_pred = st.session_state.best_model.predict(st.session_state.X_test)
        y_true = st.session_state.y_test
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Metrics")
            st.json(st.session_state.model_leaderboard[best_model_name]['metrics'])
        
        with col2:
            st.subheader("Classification Report")
            try:
                report = classification_report(y_true, y_pred, output_dict=True)
                st.json(report)
            except Exception as e:
                st.warning(f"Could not generate classification report: {e}")

        st.markdown("---")
        st.subheader("Confusion Matrix")
        try:
            cm = confusion_matrix(y_true, y_pred)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
            ax.set_xlabel("Predicted Label")
            ax.set_ylabel("True Label")
            ax.set_title("Confusion Matrix")
            st.pyplot(fig)
        except Exception as e:
            st.warning(f"Could not generate confusion matrix: {e}")
        
        st.markdown("---")
        st.subheader("Feature Importance")
        
        if st.session_state.feature_importances is not None:
            fig, ax = plt.subplots(figsize=(10, len(st.session_state.feature_importances) * 0.5))
            sns.barplot(x='importance', y='feature', data=st.session_state.feature_importances, ax=ax, palette='viridis')
            ax.set_title(f'Feature Importance for {best_model_name}')
            st.pyplot(fig)
        else:
            st.info("Feature importance is not available for this model type or could not be calculated.")

# --- Page 5: Predict ---
elif page == "5. Predict":
    st.title("Step 5: Make Predictions")
    
    if st.session_state.best_model is None:
        st.warning("Please train a model first in the 'Train Model' step.")
    else:
        st.subheader("Prediction Interface")
        mode = st.radio("Choose Prediction Mode:", ["Manual Input", "CSV File Upload"])
        
        if mode == "Manual Input":
            st.write("Enter values for each feature below:")
            input_data = {}
            for col in st.session_state.data.drop(columns=[st.session_state.target]).columns:
                dtype = st.session_state.data[col].dtype
                if np.issubdtype(dtype, np.number):
                    input_data[col] = st.number_input(f"Enter a value for '{col}':", value=float(st.session_state.data[col].mean()))
                else:
                    unique_values = st.session_state.data[col].unique().tolist()
                    input_data[col] = st.selectbox(f"Select a value for '{col}':", unique_values)
            
            if st.button("Predict"):
                input_df = pd.DataFrame([input_data])
                try:
                    prediction = st.session_state.best_model.predict(input_df)[0]
                    if st.session_state.le:
                        prediction = st.session_state.le.inverse_transform([prediction])[0]
                    st.success(f"The predicted target value is: **{prediction}**")
                    st.session_state.prediction_output = pd.DataFrame({
                        'Input': [input_data],
                        'Prediction': [prediction]
                    })
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
        
        elif mode == "CSV File Upload":
            uploaded_csv = st.file_uploader("Upload a CSV file for batch predictions", type="csv")
            if uploaded_csv is not None:
                try:
                    df_predict = pd.read_csv(uploaded_csv)
                    st.write("First 5 rows of the new data:")
                    st.write(df_predict.head())
                    
                    if st.button("Generate Predictions"):
                        predictions = st.session_state.best_model.predict(df_predict)
                        if st.session_state.le:
                            predictions = st.session_state.le.inverse_transform(predictions)
                        
                        df_predict['Prediction'] = predictions
                        st.write("### Predictions Generated:")
                        st.write(df_predict.head())
                        st.session_state.prediction_output = df_predict
                        st.success("Predictions complete! You can now download the file.")
                except Exception as e:
                    st.error(f"An error occurred during prediction: {e}")

# --- Page 6: Download Files ---
elif page == "6. Download Files":
    st.title("Step 6: Download Files")
    
    if st.session_state.data is None:
        st.warning("Please upload a dataset first.")
    else:
        st.subheader("Cleaned Dataset")
        if st.session_state.df_preprocessed is not None:
            st.markdown(get_dataset_download_link(st.session_state.df_preprocessed, "cleaned_data.csv"), unsafe_allow_html=True)
        else:
            st.info("The cleaned dataset is not yet available. Please go through the 'Train Model' step.")
        
        st.markdown("---")
        
        st.subheader("Best Model")
        if st.session_state.best_model is not None:
            st.markdown(get_model_download_link(st.session_state.best_model, "best_model.pkl"), unsafe_allow_html=True)
        else:
            st.info("The best model is not yet available. Please complete the 'Train Model' step.")
            
        st.markdown("---")
        
        st.subheader("Prediction Output")
        if st.session_state.prediction_output is not None:
            st.markdown(get_dataset_download_link(st.session_state.prediction_output, "predictions.csv"), unsafe_allow_html=True)
        else:
            st.info("No predictions have been made yet. Please use the 'Predict' step.")
