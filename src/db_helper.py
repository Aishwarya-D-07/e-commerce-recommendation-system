import os
import sqlite3
import pandas as pd

DB_PATH = "data/ecommerce.db"

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_database(csv_path="data/cleaned_ecommerce_customers.csv"):
    print("Initializing SQLite Database...")
    if not os.path.exists(csv_path):
        print(f"Cleaned CSV not found at {csv_path}. Creating it now...")
        from preprocessing import preprocess_dataset
        preprocess_dataset()
        
    df = pd.read_csv(csv_path)
    
    # Establish connection
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Drop existing table if any
    cursor.execute("DROP TABLE IF EXISTS customers")
    
    # Create table schema
    cursor.execute("""
    CREATE TABLE customers (
        Customer_ID TEXT PRIMARY KEY,
        Customer_Name TEXT,
        Age INTEGER,
        Gender TEXT,
        Annual_Income INTEGER,
        Product_Category TEXT,
        Purchase_Amount REAL,
        Purchased INTEGER,
        Total_Orders INTEGER,
        Average_Rating REAL,
        Last_Purchase_Days INTEGER,
        Spending_Score INTEGER,
        Product_Name TEXT,
        Purchase_Date TEXT,
        Churn INTEGER,
        Gender_Encoded INTEGER,
        Product_Category_Encoded INTEGER
    )
    """)
    
    # Insert data
    # Insert from dataframe directly
    cols_to_insert = [
        "Customer_ID", "Customer_Name", "Age", "Gender", "Annual_Income", 
        "Product_Category", "Purchase_Amount", "Purchased", "Total_Orders", 
        "Average_Rating", "Last_Purchase_Days", "Spending_Score", "Product_Name", 
        "Purchase_Date", "Churn", "Gender_Encoded", "Product_Category_Encoded"
    ]
    
    df_db = df[cols_to_insert]
    df_db.to_sql("customers", conn, if_exists="append", index=False)
    
    conn.commit()
    conn.close()
    print("Database initialized and loaded successfully!")

def search_customers(search_query=None, category_filter=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM customers WHERE 1=1"
    params = []
    
    if search_query:
        # Search by ID or Name
        query += " AND (Customer_ID LIKE ? OR Customer_Name LIKE ?)"
        search_param = f"%{search_query}%"
        params.extend([search_param, search_param])
        
    if category_filter and category_filter != "All":
        query += " AND Product_Category = ?"
        params.append(category_filter)
        
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_customer_by_id(customer_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM customers WHERE Customer_ID = ?", (customer_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_categories():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT DISTINCT Product_Category FROM customers ORDER BY Product_Category")
    rows = cursor.fetchall()
    conn.close()
    return [row[0] for row in rows]

def get_kpis():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Total Customers
    cursor.execute("SELECT COUNT(*) FROM customers")
    total_customers = cursor.fetchone()[0]
    
    # Total Orders
    cursor.execute("SELECT SUM(Total_Orders) FROM customers")
    total_orders = cursor.fetchone()[0] or 0
    
    # Total Revenue
    cursor.execute("SELECT SUM(Purchase_Amount * Total_Orders) FROM customers")
    total_revenue = cursor.fetchone()[0] or 0.0
    total_revenue = round(total_revenue, 2)
    
    # Average Spending (per purchase amount)
    cursor.execute("SELECT AVG(Purchase_Amount) FROM customers")
    avg_spending = cursor.fetchone()[0] or 0.0
    avg_spending = round(avg_spending, 2)
    
    # Churn Rate
    cursor.execute("SELECT AVG(Churn) * 100 FROM customers")
    churn_rate = cursor.fetchone()[0] or 0.0
    churn_rate = round(churn_rate, 2)
    
    # Active Customers
    cursor.execute("SELECT COUNT(*) FROM customers WHERE Churn = 0")
    active_customers = cursor.fetchone()[0]
    
    conn.close()
    
    return {
        "total_customers": total_customers,
        "total_orders": total_orders,
        "total_revenue": total_revenue,
        "avg_spending": avg_spending,
        "churn_rate": churn_rate,
        "active_customers": active_customers
    }

def get_monthly_sales():
    conn = get_db_connection()
    # Query sales trend (based on Purchase_Date)
    # We group by Month
    query = """
        SELECT strftime('%Y-%m', Purchase_Date) as month_val, 
               SUM(Purchase_Amount * Total_Orders) as monthly_revenue,
               SUM(Total_Orders) as monthly_orders
        FROM customers 
        GROUP BY month_val 
        ORDER BY month_val
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df.to_dict(orient="records")

def get_top_selling_products(limit=5):
    conn = get_db_connection()
    query = """
        SELECT Product_Name, Product_Category, 
               COUNT(*) as times_purchased, 
               SUM(Total_Orders) as units_sold,
               SUM(Purchase_Amount * Total_Orders) as total_sales
        FROM customers
        GROUP BY Product_Name
        ORDER BY units_sold DESC
        LIMIT ?
    """
    df = pd.read_sql_query(query, conn, params=[limit])
    conn.close()
    return df.to_dict(orient="records")

def get_category_revenue():
    conn = get_db_connection()
    query = """
        SELECT Product_Category, 
               SUM(Purchase_Amount * Total_Orders) as revenue,
               COUNT(DISTINCT Customer_ID) as distinct_customers
        FROM customers
        GROUP BY Product_Category
        ORDER BY revenue DESC
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df.to_dict(orient="records")

if __name__ == "__main__":
    init_database()
