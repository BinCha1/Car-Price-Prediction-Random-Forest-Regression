# Car Price Prediction using Random Forest Regression

## Project Description

This project aims to predict car prices using a Random Forest Regression model. The model is trained on a dataset containing various car attributes and their corresponding prices.

## Features

- Data preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- Implementation and evaluation of multiple regression models:
  - Linear Regression
  - Lasso Regression
  - Ridge Regression
  - K-Neighbors Regressor
  - Decision Tree Regressor
  - Random Forest Regressor (primary model)
- Model evaluation metrics (MAE, RMSE, R²)
- Interactive web application built with Streamlit for car price prediction

## Technologies Used

- Python
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- streamlit

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/binishachapagain2/Car-Price-Prediction-Random-Forest-Regression.git
   cd Car-Price-Prediction-Random-Forest-Regression
   ```
2. Create a virtual environment and activate it:
   ```bash
   python -m venv .randomfor
   .randomfor\Scripts\activate
   ```
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Ensure your virtual environment is activated.
2. Run the Streamlit application from the project root directory:
   ```bash
   streamlit run app.py
   ```
3. Open your web browser and navigate to the provided local URL (usually `http://localhost:8501`).
   The application provides the following sections:
   - **Data Overview**: Basic statistics and sample of the dataset.
   - **Data Exploration**: Visualizations and insights from the data.
   - **Model Training**: Train and compare different regression models.
   - **Price Prediction**: Predict car prices based on user input.

## Project Structure

```
.
├── .randomfor/             # Python virtual environment
├── README.md               # Project README file
├── app.py                  # Streamlit web application
├── car.csv                 # Dataset used for training and prediction
├── notebook/
│   └── car_price_prediction_using_random_forest.ipynb # Jupyter Notebook with detailed analysis
└── requirements.txt        # List of Python dependencies
```

## Dataset

The dataset used for this project is `car.csv`, which contains various attributes of cars and their selling prices.
