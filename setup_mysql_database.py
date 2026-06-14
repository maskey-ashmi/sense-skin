import os
import pymysql
from config import Config


def create_mysql_database():
    """Create MySQL database if it doesn't exist."""
    
    db_user = Config.DB_USER
    db_password = Config.DB_PASSWORD
    db_host = Config.DB_HOST
    db_port = int(Config.DB_PORT)
    db_name = Config.DB_NAME
    
    print(f"Attempting to connect to MySQL server at {db_host}:{db_port}...")
    
    try:
        # Connect to MySQL server without specifying database
        connection = pymysql.connect(
            host=db_host,
            port=db_port,
            user=db_user,
            password=db_password,
            cursorclass=pymysql.cursors.DictCursor
        )
        
        print("✅ Successfully connected to MySQL server!")
        
        try:
            with connection.cursor() as cursor:
                # Check if database exists
                cursor.execute(f"SHOW DATABASES LIKE '{db_name}'")
                result = cursor.fetchone()
                
                if result:
                    print(f"✅ Database '{db_name}' already exists!")
                else:
                    # Create database
                    cursor.execute(f"CREATE DATABASE {db_name} CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci")
                    print(f"✅ Database '{db_name}' created successfully!")
                
                connection.commit()
                
        finally:
            connection.close()
            
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nPlease check:")
        print("1. MySQL server is running")
        print(f"2. User '{db_user}' has correct permissions")
        print("3. Password is correct (update Config.DB_PASSWORD in config.py if needed)")
        return False
    
    return True


if __name__ == "__main__":
    success = create_mysql_database()
    if success:
        print("\n✅ MySQL database setup complete! Now you can start the Flask app.")
    else:
        print("\n❌ Failed to set up MySQL database.")
