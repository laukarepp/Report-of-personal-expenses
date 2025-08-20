#Track personal expenses and generate monthly reports.
# Property of Laura Karina Eppens
#!/usr/bin/env python3

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import datetime as dt
import os
import json
import logging
import sqlite3
import requests
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go
import dash
import dash_core_components as dcc
import dash_html_components as html
from dash.dependencies import Input, Output, State
from flask import Flask, jsonify, request
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from scipy import stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.externals import joblib
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer



# Set the random seed for reproducibility
np.random.seed(42)
# Set the style for seaborn plots
sns.set(style='whitegrid')
# Set the default figure size for matplotlib
plt.rcParams['figure.figsize'] = (12, 6)
# Set the default font size for matplotlib
plt.rcParams['font.size'] = 12
# Set the default color palette for seaborn
sns.set_palette('deep')
# Set the default theme for plotly
px.defaults.template = 'plotly_white'
# Set the default theme for dash
app = dash.Dash(__name__)
server = app.server
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# ----------------------------- FUNTIONS ----------------------------------------------------------- #


# Function to load personal expenses data
def load_expenses_data(file_path):
    """
    Load personal expenses data from a CSV file.

    Parameters:
    file_path (str): Path to the CSV file containing expenses data.

    Returns:
    DataFrame: DataFrame containing expenses data.
    """
    try:
        expenses_data = pd.read_csv(file_path)
        logging.info(f"Expenses data loaded successfully from {file_path}")
        return expenses_data

    except FileNotFoundError:
        logging.error(f"File {file_path} not found.")
        return None
    except pd.errors.EmptyDataError:
        logging.error(f"File {file_path} is empty.")
        return None
    except Exception as e:
        logging.error(f"An error occurred while loading the file: {e}")
        return None

# Function to preprocess expenses data
def preprocess_expenses_data(expenses_data):
    """
    Preprocess expenses data by converting date column to datetime format and handling missing values.
    Parameters:
    expenses_data (DataFrame): DataFrame containing expenses data.

    Returns:
    DataFrame: Preprocessed DataFrame with date as index and missing values handled.
    """
    if expenses_data is None:
        return None
    
    # Convert 'Date' column to datetime format
    if 'Date' in expenses_data.columns:
        expenses_data['Date'] = pd.to_datetime(expenses_data['Date'], errors='coerce')
        expenses_data.set_index('Date', inplace=True)
    else:
        logging.warning("No 'Date' column found in the expenses data.")

    # Handle missing values 
    expenses_data.fillna(method='ffill', inplace=True)  # Forward fill missing values
    expenses_data.fillna(method='bfill', inplace=True)
    logging.info("Expenses data preprocessed successfully.")

    return expenses_data

# Function to generate monthly report
def generate_monthly_report(expenses_data):
    """
    Generate a monthly report of expenses.

    Parameters:
    expenses_data (DataFrame): Preprocessed DataFrame containing expenses data.

    Returns:
    DataFrame: Monthly report of expenses.
    """
    if expenses_data is None:
        return None
    else:
        # Resample data to monthly frequency and sum expenses
        monthly_report = expenses_data.resample('M').sum()
        logging.info("Monthly report generated successfully.")
        return monthly_report
 
# Function to visualize expenses data
def visualize_expenses_data(expenses_data):
    """
    Visualize expenses data using a bar plot.

    Parameters:
    expenses_data (DataFrame): Preprocessed DataFrame containing expenses data.
    """
    if expenses_data is None:
        logging.error("No expenses data to visualize.")
        return
    
    # Set plot style
    sns.set(style='whitegrid')
    # Ensure 'Amount' column exists
    if 'Amount' not in expenses_data.columns:
        logging.error("No 'Amount' column found in the expenses data.")
        return
    
    # Ensure index is datetime
    if not pd.api.types.is_datetime64_any_dtype(expenses_data.index):
        logging.error("Index is not in datetime format.")
        return

    # Create a new column for month and year
    expenses_data['Month'] = expenses_data.index.to_period('M')
    
    # Group by month and sum the amounts
    monthly_expenses = expenses_data.groupby('Month')['Amount'].sum().reset_index()
    monthly_expenses['Month'] = monthly_expenses['Month'].dt.to_timestamp()

    # Plot expenses data
    plt.figure(figsize=(12, 6))
    sns.barplot(x='Month', y='Amount', data=monthly_expenses, palette='viridis')
    plt.title('Monthly Expenses')
    plt.xlabel('Month')
    plt.ylabel('Total Amount Spent')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    logging.info("Expenses data visualized successfully.")

# Function to save monthly report to CSV
def save_monthly_report(monthly_report, file_path):
    """
    Save monthly report to a CSV file.

    Parameters:
    monthly_report (DataFrame): Monthly report of expenses.
    file_path (str): Path to save the CSV file.
    """
    if monthly_report is None:
        logging.error("No monthly report to save.")
        return
    try:
        monthly_report.to_csv(file_path)
        logging.info(f"Monthly report saved successfully to {file_path}")
    except Exception as e:
        logging.error(f"An error occurred while saving the monthly report: {e}")

# Function to load monthly report from CSV
def load_monthly_report(file_path):
    """
    Load monthly report from a CSV file.

    Parameters:
    file_path (str): Path to the CSV file containing monthly report.

    Returns:
    DataFrame: Monthly report of expenses.
    """
    try:
        monthly_report = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        logging.info(f"Monthly report loaded successfully from {file_path}")
        return monthly_report
    except FileNotFoundError:
        logging.error(f"File {file_path} not found.")
        return None
    except pd.errors.EmptyDataError:
        logging.error(f"File {file_path} is empty.")
        return None
    except Exception as e:
        logging.error(f"An error occurred while loading the file: {e}")
        return None

# Function to save expenses data to a SQLite database
def save_expenses_to_db(expenses_data, db_path):
    """
    Save expenses data to a SQLite database.

    Parameters:
    expenses_data (DataFrame): Preprocessed DataFrame containing expenses data.
    db_path (str): Path to the SQLite database file.

    """
    if expenses_data is None:
        logging.error("No expenses data to save to database.")
        return
        
    try:
        conn = sqlite3.connect(db_path)
        expenses_data.to_sql('expenses', conn, if_exists='replace', index=True)
        conn.close()
        logging.info(f"Expenses data saved successfully to {db_path}")
    except Exception as e:
        logging.error(f"An error occurred while saving expenses data to database: {e}")
    except sqlite3.Error as e:
        logging.error(f"SQLite error: {e}")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")

# ------------------------------------------------------------------------------------------------------- # 



# Read file with personal expenses data
# file:
file_path = input("Introduce your personal expenses data file (CSV format) including the path: ")
# Check if the file exists
if not os.path.exists(file_path):
    logging.error(f"File {file_path} does not exist. Please check the path and try again.")
    exit(1)
# Load personal expenses data
expenses_data = load_expenses_data(file_path)
# Check if expenses data is loaded successfully
if expenses_data is None:
    logging.error("Failed to load expenses data. Please check the file format and try again.")
    exit(1)

# Preprocess expenses data
expenses_data = preprocess_expenses_data(expenses_data)
# Check if expenses data is preprocessed successfully 
if expenses_data is None:
    logging.error("Failed to preprocess expenses data. Please check the data format and " \
    "try again.")
    exit(1)

# Generate monthly report
monthly_report = generate_monthly_report(expenses_data)
# Check if monthly report is generated successfully
if monthly_report is None:
    logging.error("Failed to generate monthly report. Please check the expenses data and try again.")
    exit(1)

# Visualize expenses data
visualize_expenses_data(expenses_data)

# Save monthly report to CSV
monthly_report_file = input("Introduce the path where you want to save the monthly report (CSV format): ")
save_monthly_report(monthly_report, monthly_report_file)

# Load monthly report from CSV
monthly_report_loaded = load_monthly_report(monthly_report_file)
# Check if monthly report is loaded successfully
if monthly_report_loaded is None:
    logging.error("Failed to load monthly report. Please check the file path and try again.")

# Save expenses data to SQLite database
db_path = input("Introduce the path where you want to save the expenses data to a SQLite database: ")
save_expenses_to_db(expenses_data, db_path)
# Check if expenses data is saved to database successfully
if not os.path.exists(db_path):
    logging.error(f"Failed to save expenses data to database at {db_path}. Please check the path and try again.")



    