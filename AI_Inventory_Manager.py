import streamlit as st
import pandas as pd
import numpy as np
import os
from sklearn.tree import DecisionTreeRegressor

# --- Configuration & File Paths ---
st.set_page_config(page_title="Smart Inventory & AI", layout="wide")
DB_FILE = "inventory_db.csv"
HISTORY_FILE = "sales_history.csv"

# --- Database & History Initialization ---
def init_data():
    # Initialize Core Inventory DB
    if not os.path.exists(DB_FILE):
        data = {
            "Item ID": ["SKU001", "SKU002", "SKU003"],
            "Product Name": ["Wireless Mouse", "Mechanical Keyboard", "USB-C Hub"],
            "Current Stock": [45, 12, 85],
            "Alert Threshold": [20, 15, 30]
        }
        pd.DataFrame(data).to_csv(DB_FILE, index=False)

    # Initialize AI Training History
    if not os.path.exists(HISTORY_FILE):
        np.random.seed(42)
        history_data = {
            "Price": np.random.uniform(15, 100, 100).round(2),
            "Promo_Active": np.random.choice([0, 1], 100, p=[0.7, 0.3]),
            "Units_Sold": np.random.randint(5, 50, 100)
        }
        pd.DataFrame(history_data).to_csv(HISTORY_FILE, index=False)

def load_inventory():
    return pd.read_csv(DB_FILE)

def save_inventory(df):
    df.to_csv(DB_FILE, index=False)

# Initialize files on startup
init_data()

# --- Train AI Model ---
@st.cache_resource # Caches the model so it doesn't retrain on every single button click
def train_model():
    history_df = pd.read_csv(HISTORY_FILE)
    X = history_df[["Price", "Promo_Active"]]
    y = history_df["Units_Sold"]
    model = DecisionTreeRegressor(random_state=42, max_depth=5)
    model.fit(X, y)
    return model

ai_model = train_model()

# --- Main Dashboard UI ---
st.title("🚀 Unified Inventory & AI Predictor")
st.write("Manage your stock and forecast future demand from a single dashboard.")

# Create Navigation Tabs
tab_inventory, tab_predictive = st.tabs(["📦 Core Inventory Control", "🧠 AI Predictive Manager"])

# ==========================================
# TAB 1: CORE INVENTORY SYSTEM
# ==========================================
with tab_inventory:
    inv_df = load_inventory()
    
    # --- NEW FEATURE: Add Custom Product ---
    with st.expander("➕ Add New Custom Product", expanded=False):
        # Using a form ensures the app doesn't refresh until you click "Add to Database"
        with st.form("add_new_item_form"):
            st.write("Enter the details for the new inventory item:")
            
            form_col1, form_col2 = st.columns(2)
            with form_col1:
                new_id = st.text_input("Item ID (e.g., SKU004)")
                new_name = st.text_input("Product Name")
            with form_col2:
                new_stock = st.number_input("Initial Stock Quantity", min_value=0, value=0, step=1)
                new_threshold = st.number_input("Low Stock Alert Threshold", min_value=0, value=10, step=1)
            
            submit_btn = st.form_submit_button("Add to Database")
            
            if submit_btn:
                # Basic Validation
                if new_id.strip() == "" or new_name.strip() == "":
                    st.error("⚠️ Item ID and Product Name cannot be empty.")
                elif new_id in inv_df["Item ID"].values:
                    st.error(f"⚠️ Item ID '{new_id}' already exists in the database. Please use a unique ID.")
                else:
                    # Append new data to the dataframe
                    new_item = pd.DataFrame({
                        "Item ID": [new_id],
                        "Product Name": [new_name],
                        "Current Stock": [new_stock],
                        "Alert Threshold": [new_threshold]
                    })
                    # Use pd.concat instead of append (append is deprecated in newer pandas versions)
                    inv_df = pd.concat([inv_df, new_item], ignore_index=True)
                    save_inventory(inv_df)
                    st.success(f"✅ Successfully added **{new_name}** to the inventory!")
                    st.rerun() # Refresh the page to show the new item in the tables below

    st.divider() # Adds a clean visual line separating the new feature from the main dashboard

    # --- Existing UI: Display and Update ---
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Current Stock Levels")
        st.dataframe(inv_df, use_container_width=True)
        
        st.subheader("⚠️ Static Low Stock Alerts")
        low_stock = inv_df[inv_df["Current Stock"] <= inv_df["Alert Threshold"]]
        if not low_stock.empty:
            for _, row in low_stock.iterrows():
                st.error(f"Alert: {row['Product Name']} is low on stock! (Only {row['Current Stock']} left)")
        else:
            st.success("All stock levels are above static thresholds.")

    with col2:
        st.subheader("Update Existing Stock")
        # This dropdown will automatically include newly added custom items
        selected_item = st.selectbox("Select Product", inv_df["Product Name"])
        stock_adjustment = st.number_input("Add/Remove Stock", value=0, step=1)
        
        if st.button("Update Stock"):
            idx = inv_df.index[inv_df["Product Name"] == selected_item].tolist()[0]
            inv_df.at[idx, "Current Stock"] += stock_adjustment
            save_inventory(inv_df)
            st.success(f"Updated {selected_item} stock.")
            st.rerun()

# ==========================================
# TAB 2: AI PREDICTIVE MANAGEMENT
# ==========================================
with tab_predictive:
    st.subheader("Forecast Next Week's Demand")
    st.write("Adjust the parameters below to see how pricing and promotions affect upcoming demand.")
    
    p_col1, p_col2 = st.columns(2)
    with p_col1:
        input_price = st.number_input("Planned Selling Price ($)", value=25.0, step=1.0)
    with p_col2:
        input_promo = st.selectbox("Will there be a promotion?", ["No", "Yes"])
        promo_val = 1 if input_promo == "Yes" else 0

    if st.button("Run AI Forecast"):
        prediction = ai_model.predict([[input_price, promo_val]])
        predicted_demand = int(prediction[0])
        
        st.info(f"📈 Predicted Sales for next 7 days across all active items: **{predicted_demand} units/item**")
        
        st.subheader("Dynamic Smart Restock Recommendations")
        # Load the freshest inventory data directly for predictions
        current_inv_df = load_inventory() 
        
        for _, row in current_inv_df.iterrows():
            current_stock = row["Current Stock"]
            if current_stock < predicted_demand:
                st.error(f"**{row['Product Name']}**: You have {current_stock} left. Order **{predicted_demand - current_stock}** more units to meet projected demand.")
            else:
                st.success(f"**{row['Product Name']}**: You have {current_stock} left. Stock is sufficient for projected demand.")