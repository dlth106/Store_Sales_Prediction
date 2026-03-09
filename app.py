import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

# Set page config
st.set_page_config(page_title="BigMart Sales Prediction", layout="wide")

# Title
st.title("📊 BigMart Sales Prediction App")
st.markdown("Predict sales for products in BigMart stores using Linear Regression")

# Load model and preprocessing objects
@st.cache_resource
def load_model_artifacts():
    with open('pkl/linear_regression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('pkl/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with (open("pkl/fat_encoder.pkl", "rb")) as f:
        fat_encoder = pickle.load(f)
    with (open("pkl/location_encoder.pkl", "rb")) as f:
        location_encoder = pickle.load(f)
    with open('pkl/one_hot_encoder.pkl', 'rb') as f:
        oh_encoder = pickle.load(f)
    with open('pkl/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    return model, scaler, fat_encoder,location_encoder, oh_encoder, feature_names

try:
    model, scaler, fat_encoder, location_encoder, oh_encoder, feature_names = load_model_artifacts()
    st.success("✓ Model and preprocessing objects loaded successfully!")
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    st.stop()

# Create sidebar for input
st.sidebar.header("📝 Input Features")

# Collect user inputs
item_weight = st.sidebar.number_input("Item Weight (kg)", min_value=0.0, max_value=30.0, value=10.0, step=0.1)
item_mrp = st.sidebar.number_input("Item MRP ($)", min_value=31.0, max_value=270.0, value=150.0, step=1.0)

item_fat_content = st.sidebar.selectbox(
    "Item Fat Content",
    options=["Low Fat", "Regular"],
    index=0
)

item_type = st.sidebar.selectbox(
    "Item Type",
    options=[
        "Beverages", "Breakfast", "Dairy", "Frozen Foods", "Fruits and Vegetables",
        "Meat", "Snacks", "Seafood", "Starchy Foods", "Others"
    ],
    index=0
)

outlet_size = st.sidebar.selectbox(
    "Outlet Size",
    options=["Small", "Medium", "High"],
    index=1
)

outlet_location_type = st.sidebar.selectbox(
    "Outlet Location Type",
    options=["Tier 1", "Tier 2", "Tier 3"],
    index=0
)

outlet_type = st.sidebar.selectbox(
    "Outlet Type",
    options=["Grocery Store", "Supermarket Type1", "Supermarket Type2", "Supermarket Type3"],
    index=0
)

outlet_age = st.sidebar.slider("Outlet Age (years)", min_value=1, max_value=30, value=10, step=1)

# Create prediction button
if st.sidebar.button("🔮 Predict Sales", key="predict_btn"):
    try:
        # Create a dataframe with the input data
        input_data = pd.DataFrame({
            'Item_Weight': [item_weight],
            'Item_MRP': [item_mrp],
            'Item_Fat_Content': [item_fat_content],
            'Item_Type': [item_type],
            'Outlet_Size': [outlet_size],
            'Outlet_Location_Type': [outlet_location_type],
            'Outlet_Type': [outlet_type],
            'Outlet_Age': [outlet_age]
        })
        
        # Apply label encoding for Item_Fat_Content and Outlet_Location_Type
        input_data['Item_Fat_Content'] = fat_encoder.transform(input_data['Item_Fat_Content'])
        input_data['Outlet_Location_Type'] = location_encoder.transform(input_data['Outlet_Location_Type'])
        
        # Apply one-hot encoding for Item_Type, Outlet_Type, Outlet_Size
        oh_cols = ['Item_Type', 'Outlet_Type', 'Outlet_Size']
        oh_encoded = oh_encoder.transform(input_data[oh_cols])
        oh_encoded_df = pd.DataFrame(
            oh_encoded,
            columns=oh_encoder.get_feature_names_out(oh_cols)
        )
        
        # Combine label encoded and one-hot encoded features
        input_data_encoded = input_data[['Item_Weight', 'Item_MRP', 'Item_Fat_Content', 'Outlet_Location_Type']].copy()
        input_data_encoded = pd.concat([input_data_encoded, oh_encoded_df], axis=1)
        
        # Drop the original categorical columns
        input_data_encoded = input_data_encoded.drop(['Item_Type', 'Outlet_Type', 'Outlet_Size'], axis=1, errors='ignore')
        
        # Reorder columns to match training data (for numerical features)
        numerical_cols = ['Item_Weight', 'Item_MRP', 'Outlet_Age']
        cols_to_scale = []
        for col in numerical_cols:
            if col in input_data_encoded.columns:
                cols_to_scale.append(col)
            elif col == 'Outlet_Age':
                input_data_encoded['Outlet_Age'] = outlet_age
                cols_to_scale.append('Outlet_Age')
        
        # Scale numerical features
        for col in cols_to_scale:
            if col in input_data_encoded.columns:
                col_data = input_data_encoded[col].values.reshape(-1, 1)
                input_data_encoded[col] = scaler.transform(col_data)
        
        # Ensure all features are present, in the right order
        for feature in feature_names:
            if feature not in input_data_encoded.columns:
                input_data_encoded[feature] = 0
        
        # Select only the required features in the correct order
        X_input = input_data_encoded[feature_names]
        
        # Make prediction
        prediction = model.predict(X_input)[0]
        
        # Display results
        st.markdown("---")
        st.header("📈 Prediction Results")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric(
                label="Predicted Sales Value",
                value=f"$ {prediction:,.2f}",
                delta=None
            )
        
        with col2:
            st.info(f"Based on Linear Regression Model")
        
        # Display input summary
        st.subheader("📋 Input Summary")
        summary_data = {
            'Feature': ['Item Weight', 'Item MRP', 'Item Fat Content', 'Item Type', 
                       'Outlet Size', 'Outlet Location Type', 'Outlet Type', 'Outlet Age'],
            'Value': [f'{item_weight} kg', f'$ {item_mrp}', item_fat_content, item_type,
                     outlet_size, outlet_location_type, outlet_type, f'{outlet_age} years']
        }
        summary_df = pd.DataFrame(summary_data)
        st.table(summary_df)
        
    except Exception as e:
        st.error(f"Error in prediction: {str(e)}")
        st.info("Please ensure all preprocessing artifacts are available in the working directory.")

# Display model information
st.sidebar.markdown("---")
st.sidebar.header("ℹ️ Model Information")
st.sidebar.markdown("""
- **Model**: Linear Regression
- **Target**: Item Outlet Sales ($)
- **Training Size**: ~8,500 samples
- **Features**: 8 input features
""")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>BigMart Sales Prediction | Linear Regression Model</p>
    <p><small>Predictions are for educational and demonstration purposes only.</small></p>
</div>
""", unsafe_allow_html=True)
