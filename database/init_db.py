import os
import sys
from dotenv import load_dotenv

# Add backend directory to sys.path so we can import database
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.join(os.path.dirname(current_dir), "backend")
sys.path.insert(0, backend_dir)

load_dotenv(os.path.join(backend_dir, ".env"))

def main():
    print("=" * 60)
    print("EmoSense AI — Database Initialization and Health Check")
    print("=" * 60)

    from database import check_db_health, db_manager, DB_HOST, DB_PORT, DB_USER, DB_NAME

    print(f"Target Host: {DB_HOST}:{DB_PORT}")
    print(f"Target User: {DB_USER}")
    print(f"Target Database: {DB_NAME}")
    print(f"Active DB Engine: {db_manager.db_type.upper()}")

    ok, details = check_db_health()
    if ok:
        print(f"\n[SUCCESS] Database is ready and healthy!")
        print(f"Details: {details}")
    else:
        print(f"\n[WARNING] Database check returned an error:")
        print(f"Details: {details}")

    print("\nInitialization routine complete.")

if __name__ == "__main__":
    main()
