## Sale Prediction Project:

### Project Overview:

Retail businesses rely on accurate sales forecasting to optimize inventory management, reduce stock shortages, and improve supply chain efficiency. This project focuses on predicting product sales across different BigMart outlets using machine learning techniques.

By analyzing historical sales data and product characteristics, the model aims to identify patterns that influence product demand and accurately predict future sales.

### Problem Statement
Shopping malls and retail stores such as BigMart collect large volumes of sales data for each product sold at their outlets. Analyzing this data can help businesses understand demand patterns and forecast future sales.

The objective of this project is to build a **machine learning model that predicts the sales of products at different BigMart stores** based on product attributes and store characteristics.



### Dataset

BigMart Sales Dataset from Kaggle

Dataset link:  
https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data

The dataset contains two files:

- **Train dataset:** 8523 observations with both input features and target variable
- **Test dataset:** 5681 observations where sales must be predicted

---

## Dataset Features

| Feature | Description |
|------|------|
| Item_Identifier | Unique product identifier |
| Item_Weight | Weight of the product |
| Item_Fat_Content | Indicates whether the product is low fat or regular |
| Item_Visibility | Percentage of total display area allocated to the product |
| Item_Type | Category of the product |
| Item_MRP | Maximum Retail Price of the product |
| Outlet_Identifier | Unique store identifier |
| Outlet_Establishment_Year | Year when the outlet was established |
| Outlet_Size | Size of the store |
| Outlet_Location_Type | Type of city where the store is located |
| Outlet_Type | Type of store (grocery store or supermarket) |
| Item_Outlet_Sales | Sales of the product at the store (Target variable) |

### Results

Several machine learning models were evaluated to determine the best approach for predicting product sales. The models were compared using common regression evaluation metrics:

- **Mean Absolute Error (MAE)**
- **Root Mean Squared Error (RMSE)**
- **R² Score**

The model with the **lowest RMSE and MAE** and the **highest R² score** is considered the best-performing model. Lower RMSE and MAE indicate that the model's predictions are closer to the actual sales values, while a higher R² score suggests that the model explains a larger proportion of the variance in `Item_Outlet_Sales`.

Among the tested models, **Linear Regression** and **Random Forest Regressor** showed strong performance. Tree-based models such as Random Forest are generally effective because they can capture nonlinear relationships and handle skewed data distributions.

However, **Linear Regression was selected as the final model** for deployment due to its simplicity, interpretability, and stable prediction performance.

---

## Streamlit Web

To make the model more practical and interactive, a **Streamlit web application** was developed.

The application allows users to **input their own product and store information** to generate sales predictions in real time.

Users can enter features such as:

- Item Weight
- Item Fat Content
- Item Visibility
- Item Type
- Item MRP
- Outlet Size
- Outlet Location Type
- Outlet Type
- Outlet Establishment Year

After entering the required values, the model processes the inputs and **predicts the expected sales for the product at a specific outlet**.

This interactive interface demonstrates how machine learning models can be integrated into simple web applications to support **data-driven decision making in retail businesses**.

