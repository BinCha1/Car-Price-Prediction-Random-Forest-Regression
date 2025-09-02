import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning imports
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

import pickle
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Car Price Prediction App",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.metric-container {
    background-color: #f0f2f6;
    padding: 1rem;
    border-radius: 0.5rem;
    border-left: 5px solid #1f77b4;
}
.stAlert {
    background-color: #e6f3ff;
    border: 1px solid #b3d9ff;
}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_sample_data():
    """Load sample car data for demonstration"""
    # Create sample data similar to the original dataset
    np.random.seed(42)
    n_samples = 1000
    
    models = ['Swift', 'City', 'Verna', 'Innova', 'Fortuner', 'i20', 'Grand i10', 'Xcent', 'Elantra', 'Creta']
    seller_types = ['Individual', 'Dealer', 'Trustmark Dealer']
    fuel_types = ['Petrol', 'Diesel', 'CNG', 'LPG']
    transmission_types = ['Manual', 'Automatic']
    
    data = {
        'model': np.random.choice(models, n_samples),
        'vehicle_age': np.random.randint(0, 20, n_samples),
        'km_driven': np.random.randint(10000, 200000, n_samples),
        'seller_type': np.random.choice(seller_types, n_samples),
        'fuel_type': np.random.choice(fuel_types, n_samples),
        'transmission_type': np.random.choice(transmission_types, n_samples),
        'mileage': np.random.uniform(10, 25, n_samples),
        'engine': np.random.randint(800, 2000, n_samples),
        'max_power': np.random.uniform(50, 200, n_samples),
        'seats': np.random.choice([4, 5, 7, 8], n_samples)
    }
    
    # Generate selling price based on features (simplified model)
    df = pd.DataFrame(data)
    base_price = 500000
    price_factors = (
        (df['engine'] / 1000) * 200000 +
        (df['max_power'] / 100) * 150000 +
        (25 - df['vehicle_age']) * 20000 +
        (25 - df['mileage']) * 10000 +
        np.where(df['transmission_type'] == 'Automatic', 100000, 0) +
        np.where(df['fuel_type'] == 'Diesel', 50000, 0) +
        np.random.normal(0, 50000, n_samples)
    )
    
    df['selling_price'] = np.maximum(base_price + price_factors, 50000)
    df['selling_price'] = df['selling_price'].round().astype(int)
    
    return df

def evaluate_model(true, predicted):
    """Evaluate model performance"""
    mae = mean_absolute_error(true, predicted)
    mse = mean_squared_error(true, predicted)
    rmse = np.sqrt(mse)
    r2_square = r2_score(true, predicted)
    return mae, rmse, r2_square

def preprocess_data(df):
    """Preprocess the data for model training"""
    # Create a copy
    df_processed = df.copy()
    
    # Label encode model
    le = LabelEncoder()
    df_processed['model'] = le.fit_transform(df_processed['model'])
    
    # Features and target
    X = df_processed.drop(['selling_price'], axis=1)
    y = df_processed['selling_price']
    
    # Define feature types
    num_features = X.select_dtypes(exclude="object").columns
    onehot_columns = ['seller_type', 'fuel_type', 'transmission_type']
    
    # Create preprocessor
    preprocessor = ColumnTransformer([
        ("OneHotEncoder", OneHotEncoder(drop='first'), onehot_columns),
        ("StandardScaler", StandardScaler(), num_features)
    ], remainder='passthrough')
    
    # Transform features
    X_processed = preprocessor.fit_transform(X)
    
    return X_processed, y, preprocessor, le

def train_models(X, y):
    """Train multiple models and return results"""
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models
    models = {
        "Linear Regression": LinearRegression(),
        "Lasso": Lasso(),
        "Ridge": Ridge(),
        "K-Neighbors Regressor": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(),
        "Random Forest Regressor": RandomForestRegressor(random_state=42)
    }
    
    results = {}
    trained_models = {}
    
    # Train and evaluate each model
    for name, model in models.items():
        model.fit(X_train, y_train)
        
        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Evaluation
        train_mae, train_rmse, train_r2 = evaluate_model(y_train, y_train_pred)
        test_mae, test_rmse, test_r2 = evaluate_model(y_test, y_test_pred)
        
        results[name] = {
            'train_mae': train_mae,
            'train_rmse': train_rmse,
            'train_r2': train_r2,
            'test_mae': test_mae,
            'test_rmse': test_rmse,
            'test_r2': test_r2
        }
        
        trained_models[name] = model
    
    return results, trained_models, X_train, X_test, y_train, y_test

def main():
    st.title("🚗 Car Price Prediction App")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "📊 Data Overview", 
        "🔍 Data Exploration", 
        "🤖 Model Training", 
        "💰 Price Prediction"
    ])
    
    # Load data
    if 'df' not in st.session_state:
        st.session_state.df = load_sample_data()
    
    df = st.session_state.df
    
    if page == "📊 Data Overview":
        st.header("Dataset Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Cars", len(df))
        with col2:
            st.metric("Features", len(df.columns) - 1)
        with col3:
            st.metric("Avg Price", f"₹{df['selling_price'].mean():,.0f}")
        with col4:
            st.metric("Max Price", f"₹{df['selling_price'].max():,.0f}")
        
        st.subheader("Sample Data")
        st.dataframe(df.head(10))
        
        st.subheader("Data Information")
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Data Shape:**", df.shape)
            st.write("**Missing Values:**")
            missing_vals = df.isnull().sum()
            if missing_vals.sum() == 0:
                st.success("No missing values found!")
            else:
                st.dataframe(missing_vals[missing_vals > 0])
        
        with col2:
            st.write("**Data Types:**")
            st.dataframe(df.dtypes)
    
    elif page == "🔍 Data Exploration":
        st.header("Data Exploration")
        
        # Price distribution
        st.subheader("Price Distribution")
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['selling_price'], bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Selling Price (₹)')
        ax.set_ylabel('Count')
        ax.set_title('Distribution of Car Prices')
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        
        # Feature analysis
        st.subheader("Feature Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Vehicle age vs price
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(df['vehicle_age'], df['selling_price'], alpha=0.6)
            z = np.polyfit(df['vehicle_age'], df['selling_price'], 1)
            p = np.poly1d(z)
            ax.plot(df['vehicle_age'], p(df['vehicle_age']), "r--", alpha=0.8)
            ax.set_xlabel('Vehicle Age (years)')
            ax.set_ylabel('Selling Price (₹)')
            ax.set_title('Vehicle Age vs Selling Price')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Transmission type
            fig, ax = plt.subplots(figsize=(10, 6))
            transmission_data = [df[df['transmission_type'] == t]['selling_price'].values 
                               for t in df['transmission_type'].unique()]
            ax.boxplot(transmission_data, labels=df['transmission_type'].unique())
            ax.set_xlabel('Transmission Type')
            ax.set_ylabel('Selling Price (₹)')
            ax.set_title('Price by Transmission Type')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        with col2:
            # KM driven vs price
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.scatter(df['km_driven'], df['selling_price'], alpha=0.6)
            z = np.polyfit(df['km_driven'], df['selling_price'], 1)
            p = np.poly1d(z)
            ax.plot(df['km_driven'], p(df['km_driven']), "r--", alpha=0.8)
            ax.set_xlabel('KM Driven')
            ax.set_ylabel('Selling Price (₹)')
            ax.set_title('KM Driven vs Selling Price')
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
            
            # Fuel type
            fig, ax = plt.subplots(figsize=(10, 6))
            fuel_data = [df[df['fuel_type'] == f]['selling_price'].values 
                        for f in df['fuel_type'].unique()]
            ax.boxplot(fuel_data, labels=df['fuel_type'].unique())
            ax.set_xlabel('Fuel Type')
            ax.set_ylabel('Selling Price (₹)')
            ax.set_title('Price by Fuel Type')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        # Correlation heatmap
        st.subheader("Feature Correlations")
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        corr_matrix = df[numeric_cols].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=ax)
        ax.set_title('Correlation Matrix of Numeric Features')
        st.pyplot(fig)
    
    elif page == "🤖 Model Training":
        st.header("Model Training & Evaluation")
        
        if st.button("Train Models", type="primary"):
            with st.spinner("Preprocessing data and training models..."):
                # Preprocess data
                X, y, preprocessor, label_encoder = preprocess_data(df)
                
                # Train models
                results, trained_models, X_train, X_test, y_train, y_test = train_models(X, y)
                
                # Store in session state
                st.session_state.results = results
                st.session_state.trained_models = trained_models
                st.session_state.preprocessor = preprocessor
                st.session_state.label_encoder = label_encoder
                st.session_state.X_test = X_test
                st.session_state.y_test = y_test
            
            st.success("Models trained successfully!")
        
        if 'results' in st.session_state:
            st.subheader("Model Performance Comparison")
            
            # Create results dataframe
            results_df = pd.DataFrame(st.session_state.results).T
            results_df = results_df.round(4)
            
            # Display results table
            st.dataframe(results_df)
            
            # Performance visualization
            col1, col2 = st.columns(2)
            
            with col1:
                fig, ax = plt.subplots(figsize=(10, 6))
                models = list(results_df.index)
                r2_scores = results_df['test_r2'].values
                bars = ax.bar(models, r2_scores)
                ax.set_xlabel('Models')
                ax.set_ylabel('R² Score')
                ax.set_title('R² Score Comparison (Test Set)')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                
                # Add value labels on bars
                for bar, score in zip(bars, r2_scores):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{score:.3f}', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            with col2:
                fig, ax = plt.subplots(figsize=(10, 6))
                rmse_scores = results_df['test_rmse'].values
                bars = ax.bar(models, rmse_scores, color='orange')
                ax.set_xlabel('Models')
                ax.set_ylabel('RMSE')
                ax.set_title('RMSE Comparison (Test Set)')
                ax.grid(True, alpha=0.3)
                plt.xticks(rotation=45)
                
                # Add value labels on bars
                for bar, score in zip(bars, rmse_scores):
                    height = bar.get_height()
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{score:.0f}', ha='center', va='bottom')
                
                plt.tight_layout()
                st.pyplot(fig)
            
            # Best model
            best_model_name = results_df['test_r2'].idxmax()
            st.success(f"🏆 Best Model: **{best_model_name}** with R² Score: {results_df.loc[best_model_name, 'test_r2']:.4f}")
    
    elif page == "💰 Price Prediction":
        st.header("Car Price Prediction")
        
        if 'trained_models' not in st.session_state:
            st.warning("Please train the models first by going to the 'Model Training' page.")
            return
        
        st.subheader("Enter Car Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            model = st.selectbox("Car Model", df['model'].unique())
            vehicle_age = st.slider("Vehicle Age (years)", 0, 20, 5)
            km_driven = st.slider("KM Driven", 10000, 200000, 50000, step=5000)
            seller_type = st.selectbox("Seller Type", df['seller_type'].unique())
            fuel_type = st.selectbox("Fuel Type", df['fuel_type'].unique())
        
        with col2:
            transmission_type = st.selectbox("Transmission Type", df['transmission_type'].unique())
            mileage = st.slider("Mileage (km/l)", 8.0, 30.0, 15.0, step=0.5)
            engine = st.slider("Engine (CC)", 800, 2000, 1200, step=50)
            max_power = st.slider("Max Power (bhp)", 50.0, 300.0, 100.0, step=5.0)
            seats = st.selectbox("Number of Seats", [4, 5, 7, 8])
        
        if st.button("Predict Price", type="primary"):
            # Create input dataframe
            input_data = pd.DataFrame({
                'model': [model],
                'vehicle_age': [vehicle_age],
                'km_driven': [km_driven],
                'seller_type': [seller_type],
                'fuel_type': [fuel_type],
                'transmission_type': [transmission_type],
                'mileage': [mileage],
                'engine': [engine],
                'max_power': [max_power],
                'seats': [seats]
            })
            
            # Preprocess input
            input_data['model'] = st.session_state.label_encoder.transform(input_data['model'])
            input_processed = st.session_state.preprocessor.transform(input_data)
            
            # Make predictions with all models
            st.subheader("Price Predictions")
            
            predictions = {}
            for name, model in st.session_state.trained_models.items():
                pred = model.predict(input_processed)[0]
                predictions[name] = pred
            
            # Display predictions
            pred_df = pd.DataFrame(list(predictions.items()), columns=['Model', 'Predicted Price'])
            pred_df['Predicted Price'] = pred_df['Predicted Price'].round().astype(int)
            pred_df['Formatted Price'] = pred_df['Predicted Price'].apply(lambda x: f"₹{x:,}")
            
            # Show table
            st.dataframe(pred_df[['Model', 'Formatted Price']], hide_index=True)
            
            # Best model prediction
            best_model_name = pd.DataFrame(st.session_state.results).T['test_r2'].idxmax()
            best_prediction = predictions[best_model_name]
            
            st.success(f"💡 **Best Model Prediction ({best_model_name}):** ₹{best_prediction:,.0f}")
            
            # Prediction visualization
            fig, ax = plt.subplots(figsize=(12, 6))
            models = pred_df['Model'].values
            prices = pred_df['Predicted Price'].values
            bars = ax.bar(models, prices, color='skyblue', edgecolor='navy')
            ax.set_xlabel('Models')
            ax.set_ylabel('Predicted Price (₹)')
            ax.set_title('Price Predictions by Different Models')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            
            # Add value labels on bars
            for bar, price in zip(bars, prices):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'₹{price:,.0f}', ha='center', va='bottom', rotation=90)
            
            # Highlight best model
            best_idx = list(models).index(best_model_name)
            bars[best_idx].set_color('gold')
            bars[best_idx].set_edgecolor('orange')
            
            plt.tight_layout()
            st.pyplot(fig)

if __name__ == "__main__":
    main()