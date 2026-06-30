import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder

def preprocess_dataset(input_path="data/ecommerce_customers.csv", output_path="data/cleaned_ecommerce_customers.csv"):
    print("Starting data preprocessing...")
    
    # 1. Load data
    if not os.path.exists(input_path):
        from data_generator import generate_synthetic_data
        df = generate_synthetic_data()
    else:
        df = pd.read_csv(input_path)
        
    print(f"Loaded raw dataset with {df.shape[0]} rows and {df.shape[1]} columns.")

    # 2. Remove duplicate records
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        df = df.drop_duplicates()
        print(f"Removed {duplicate_count} duplicate records.")
    else:
        print("No duplicate records found.")

    # 3. Handle missing values (for safety)
    # Fill numerical columns with median and categorical with mode
    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=[object]).columns
    
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled missing values in '{col}' with median: {median_val}")
            
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0]
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in '{col}' with mode: {mode_val}")

    # 4. Outlier detection and handling
    # Let's cap outliers at the 1st and 99th percentiles for continuous variables: Annual_Income, Purchase_Amount
    for col in ['Annual_Income', 'Purchase_Amount']:
        lower_bound = df[col].quantile(0.01)
        upper_bound = df[col].quantile(0.99)
        outliers = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
        if outliers > 0:
            df[col] = np.clip(df[col], lower_bound, upper_bound)
            print(f"Handled {outliers} outliers in '{col}' by capping at 1st and 99th percentiles.")

    # 5. Feature Engineering: Derive 'Churn' column logically
    # Logic: Customers who have not purchased in more than 90 days are flagged as Churn = 1 (inactive/churned).
    # Retail standards typically consider 90 days of inactivity as a churn indicator for regular buyers.
    # Additionally, if a customer has rated their experience below 3.0 and has been inactive for more than 60 days, 
    # they are also marked as Churn = 1 due to high dissatisfaction risk.
    
    df['Churn'] = 0
    df.loc[df['Last_Purchase_Days'] > 90, 'Churn'] = 1
    df.loc[(df['Last_Purchase_Days'] > 60) & (df['Average_Rating'] < 3.0), 'Churn'] = 1
    print(f"Derived 'Churn' column. Churn count: {df['Churn'].sum()} out of {len(df)} customers.")

    # 6. Encode Categorical Variables
    # We will fit LabelEncoders for Gender and Product_Category and save them for the web dashboard.
    os.makedirs("models", exist_ok=True)
    
    gender_encoder = LabelEncoder()
    df['Gender_Encoded'] = gender_encoder.fit_transform(df['Gender'])
    joblib.dump(gender_encoder, "models/gender_encoder.joblib")
    
    category_encoder = LabelEncoder()
    df['Product_Category_Encoded'] = category_encoder.fit_transform(df['Product_Category'])
    joblib.dump(category_encoder, "models/category_encoder.joblib")
    
    print("Categorical variables encoded and encoders saved to models/")

    # 7. Scale Numerical Features (create a standard scaler and save it)
    # The columns we want to scale for modeling:
    features_to_scale = [
        'Age', 
        'Gender_Encoded', 
        'Annual_Income', 
        'Product_Category_Encoded', 
        'Total_Orders', 
        'Average_Rating', 
        'Last_Purchase_Days'
    ]
    
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features_to_scale])
    
    # Save the scaler
    joblib.dump(scaler, "models/scaler.joblib")
    print("StandardScaler fitted and saved to models/")
    
    # Create scaled dataframe columns for verification/advanced usage if needed
    for i, col in enumerate(features_to_scale):
        df[f'{col}_Scaled'] = scaled_features[:, i]

    # Save cleaned dataset
    df.to_csv(output_path, index=False)
    print(f"Preprocessed dataset saved to {output_path}")
    return df

if __name__ == "__main__":
    preprocess_dataset()
