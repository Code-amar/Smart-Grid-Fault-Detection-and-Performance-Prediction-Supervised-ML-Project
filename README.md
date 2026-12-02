# Smart-Grid-Fault-Detection-and-Performance-Prediction-Supervised-ML-Project

# Smart Grid Analytics: Fault Detection & Energy Efficiency Prediction

**An End-to-End Supervised Machine Learning Project**

---

## 1. Project Introduction

Smart grids generate large volumes of operational and environmental data. Analyzing this information can help identify potential equipment failures and improve energy utilization.

This project applies machine learning techniques to smart grid data to develop predictive solutions for two important use cases:

- **Fault Classification:** Identify potential transformer faults using operational and sensor measurements.
- **Efficiency Regression:** Estimate power efficiency based on energy generation and consumption parameters.

The overall objective is to explore grid performance, identify patterns in operational data, and develop predictive models that support better energy management and grid reliability.

---

## 2. Dataset Information

The project uses a structured Smart Grid dataset containing 50,000 observations and 16 features.

| Attribute | Details |
|---|---|
| Total Records | 50,000 |
| Total Features | 16 |
| Data Categories | Sensor readings and environmental variables |
| Learning Approach | Supervised Machine Learning |
| Classification Target | Transformer Fault |
| Regression Target | Power Efficiency |

### Feature Description

The dataset includes the following operational parameters:

| Feature | Description |
|---|---|
| Timestamp | Date and time of measurement |
| Voltage (V) | Electrical voltage readings |
| Current (A) | Current drawn by connected loads |
| Power Consumption (kW) | Real power consumed |
| Reactive Power (kVAR) | Reactive component of electrical power |
| Power Factor | Ratio of real power to apparent power |
| Solar Power (kW) | Energy generated through solar sources |
| Wind Power (kW) | Energy generated through wind sources |
| Grid Supply (kW) | Power received from the main grid |
| Voltage Fluctuation (%) | Variation in voltage levels |
| Overload Condition | Indicates whether the system is overloaded |
| Transformer Fault | Binary indicator of transformer failure |
| Temperature (°C) | Environmental temperature |
| Humidity (%) | Relative humidity |
| Electricity Price (USD/kWh) | Electricity pricing information |
| Predicted Load (kW) | Forecasted electricity demand |

---

## 3. Exploratory Data Analysis

A detailed EDA process was performed to understand the dataset, examine variable distributions, and identify relationships between different grid parameters.

### Major Findings

- The dataset contains no missing values.
- Most numerical features exhibit approximately normal distributions.
- Transformer faults account for approximately 3% of observations, indicating significant class imbalance.
- Correlations between features are generally weak, making fault identification challenging.
- Solar generation, wind generation, and grid supply have a strong influence on power efficiency.

EDA helped establish the characteristics of the dataset and identify potential challenges before model development.

---

## 4. Data Preparation & Feature Engineering

The following preprocessing operations were performed before training the machine learning models:

1. **Datetime Conversion:** Converted timestamp information into datetime format.
2. **Target Construction:** Created a continuous power efficiency variable.
3. **Categorical Encoding:** Applied Label Encoding to categorical fields.
4. **Feature Scaling:** Used StandardScaler to standardize regression model features.
5. **Class Imbalance Treatment:** Applied SMOTE to address the minority class problem in transformer fault detection.

### Power Efficiency Calculation

A derived target variable was created using the following formula:

\[
Efficiency(\%) =
\frac{Power\ Consumption}
{Grid\ Supply + Solar\ Power + Wind\ Power}
\times 100
\]

This metric represents the relationship between consumed power and the combined available power supply.

---

## 5. Predictive Modeling Approach

Two independent machine learning pipelines were developed to address the classification and regression problems.

### A. Transformer Fault Classification

The classification pipeline aims to predict whether a transformer fault occurs based on grid operational measurements.

**Algorithms Implemented:**

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting Classifier

**Evaluation Criteria:**

- Accuracy
- F1 Score
- ROC-AUC

#### Classification Performance

| Algorithm | Accuracy | F1 Score | ROC-AUC |
|---|---:|---:|---:|
| Logistic Regression | 32.4% | 0.0519 | 0.46 |
| Decision Tree | 80.0% | 0.0450 | 0.49 |
| Random Forest | 91.8% | 0.0378 | 0.49 |
| Gradient Boosting | 59.3% | 0.0521 | 0.49 |

**Selected Model: Gradient Boosting Classifier**

Gradient Boosting achieved the highest F1 Score of 0.0521 among the evaluated classification models.

Despite the high accuracy of Random Forest, its low F1 Score highlights the limitations of accuracy as an evaluation metric for imbalanced datasets.

### B. Power Efficiency Regression

The regression pipeline focuses on estimating power efficiency using available grid and environmental features.

**Algorithms Implemented:**

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor

**Evaluation Criteria:**

- R² Score
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)

#### Regression Performance

| Algorithm | R² Score | RMSE | MAE |
|---|---:|---:|---:|
| Linear Regression | 0.757 | 8.97 | 5.89 |
| Decision Tree | 0.988 | 1.93 | 0.94 |
| Random Forest | 0.997 | 0.97 | 0.36 |
| Gradient Boosting | 0.983 | 2.33 | 1.14 |

**Selected Model: Random Forest Regressor**

Random Forest delivered the best regression performance, achieving an R² score of 0.997, RMSE of 0.97, and MAE of 0.36.

These results indicate strong predictive performance on the evaluated dataset.

---

## 6. Results & Interpretation

The experimental results demonstrate different levels of predictive performance across the two machine learning tasks.

**Fault Detection**

- Transformer fault classification remains challenging because of the approximately 3% minority-class representation.
- Weak feature correlations make it difficult to distinguish fault and non-fault observations.
- SMOTE was applied to improve minority-class representation.
- Gradient Boosting achieved the highest F1 Score among the tested classifiers.

**Power Efficiency Estimation**

- Regression models performed considerably better than classification models.
- Tree-based algorithms captured the relationships between input variables and power efficiency effectively.
- Random Forest achieved the highest R² score and lowest prediction errors.

---

## 7. Prediction Pipeline & Deliverables

The final implementation generates predictions using the selected classification and regression models.

**Final Models:**
- Gradient Boosting Classifier — Transformer Fault Prediction
- Random Forest Regressor — Power Efficiency Estimation

**Generated Output:**

`smart_grid_predictions.csv`

The output file contains:
- Predicted transformer fault status.
- Predicted power efficiency.
- Corresponding timestamps for prediction mapping.

These predictions can serve as inputs for analytical dashboards and future grid-monitoring applications.

---

## 8. Technology & Libraries

| Category | Tools |
|---|---|
| Programming Language | Python |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Imbalanced Data Handling | Imbalanced-learn (SMOTE) |
| Data Visualization | Matplotlib, Seaborn |
| Development Environment | Jupyter Notebook |

---

## 9. Project Limitations & Future Enhancements

Although the regression pipeline achieved strong results, transformer fault classification requires further investigation.

Potential improvements include:

- Engineering time-dependent features such as lag variables and rolling averages.
- Incorporating additional transformer-specific fault indicators.
- Exploring anomaly detection techniques for rare fault events.
- Improving classification performance through further feature engineering and model optimization.
- Developing a real-time prediction service using FastAPI or Flask.

---

## 10. Conclusion

This project demonstrates the application of supervised machine learning to two important smart grid challenges: transformer fault identification and power efficiency estimation.

The Random Forest Regressor achieved an R² score of 0.997, demonstrating excellent regression performance. However, fault classification remained difficult because of significant class imbalance and weak relationships between available features.

The findings highlight the importance of appropriate evaluation metrics, effective preprocessing, and feature engineering when developing predictive solutions for smart grid applications.

**Project Focus:** Data Analysis | Exploratory Data Analysis | Feature Engineering | Classification | Regression | Predictive Analytics

---

*Developed as a Machine Learning project focused on smart grid reliability and energy efficiency.*
