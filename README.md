# smart-irrigation-system-ML

A Machine Learning classification project built for ACE-AI & ML workshop that predicts whether a DC water pump should be ON or OFF from soil and the  environmental sensor readings to reduce unnecessary water wastage.

## Problem Overview
Crop water needs change with soil moisture and the environmental conditions such as temperature and humidity. Predicting pump status from sensor data helps automate irrigation decisions and over-watering.

## Dataset
**Source:** [Mendeley Data - Smart Irrigation Dataset](https://data.mendeley.com/datasets/krsjvfvbsk/1)
**Input features:** 'date', 'Soil Moisture Resistance(Ohm)','Ambient Temperature (deg. C)' , 'Atmospheric Humidity (%)' 
**Target Column:** 'DC Water pump Status'
**Dataset size:** '5,857' rows x '5' Columns

## Workflow & Deliverables

### 1.Data processing 
-Loaded the CSV file and recorded exact column names, data types, and target labels.
-Checked for missing values, duplicate records and the outliers using IQR  method.
-Decided to keep them as it is .since they represent real dry/wet soil, temperature readings and the soil moist resistance outlier and Ambient temperature outlier is about 8.09% and 11.81% , so dropping them will lead to lose up to ~19.9% of the data in the dataset.

### 2. Data Analysis & Insights (EDA)
- Looked at basic summary stats , distributions, and correlations across the sensor readings. Analyzed using Box plot to visually note the outliers in each column,
  Countplot to know the target distribution, and used histogram, KDE, Correlation Heatmaps for the data analysis.
  -**key Finding:** ' Soil Moisture Resistance (Ohm)' Showed the strongest relationship with pump status compared to temperature and humidity.

  ### 3. feature extraction and model training
  -Extracted 'hour' and 'day' from the 'date' column and dropped the raw timestamp.
  - Train-Test split is done, which prevents the Data leakage and the scaling is done with the StandardScaler .
  - Trained and compared four classification models: Logistic Regression, Decision Tree, Random Forest, and XGBoost.
  - Evaluated the models using Accuracy, precision,Recall,F1-score,and ROC-AUC.
  - Because the tree-based models all reached 100% accuracy , I used 'GridSearchCV' (with 5-fold cross-validation) to find the simplest Decision Tree(max_depth=1) and verified that 0 rows in the dataset broke the '500 Ohm' threshold rule.
  - **key insight:** The dataset purely follows a threshold rule where the pump status turns **ON** when 'Soil Moisture Resistance(Ohm)' is  500 or above.

### 4. Inference and Evaluation
- Logistic Regression: 96.7% accuracy (F1: 0.97, Precision: 1.0, Recall: 0.94)
- Decision Tree, Random Forest, and XGBoost: all got 100% accuracy (1.0 across all metrics)
- the confusion matrix  is implemented and the classification report for the **Tuned Decision Tree** showed **492** correct OFF predictions, **680** correct ON predictions, and **0** errors.

## Feature Importance & Deployment
- **Top influencing factors:** 'Soil Moisture Resistance(Ohm)' had an importance score of **1.0**,while temperature ,humidity, 'hour', and 'day' were all **0.0**.
- **Decision support & saving:** Verified with a live sample prediction ('Soil Moisture Resistance = 550' , ' Temperature = 31.5' , 'Humidity = 40' ,'Hour=10','day=15' **Pump status: ON**). Saved the preprocessor and model using 'joblib' as 'irrigation_preprocessor.pkl' and 'best_irrigation_model.pkl'.

## Repository Files 
- irrigation_system.ipynb - Complete Colab notebook with data cleaning,EDA, modeling , tuning ,evaluation , feature importance.
-'best_irrigation_model.pkl' - Saved tuned Decision Tree Model
- 'irrigation_preprocessor.pkl' - Saved 'StandardScaler' preprocessor
- 'README.md' - Project overview
  
