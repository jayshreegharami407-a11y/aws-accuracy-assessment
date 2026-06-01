import sqlite3

conn = sqlite3.connect(
    "database/weather.db"
)

cursor = conn.cursor()

cursor.execute("""

CREATE TABLE IF NOT EXISTS weather_data(

id INTEGER PRIMARY KEY AUTOINCREMENT,

date TEXT,

time TEXT,

source TEXT,

rainfall REAL,

temperature REAL,

rh REAL,

mslp REAL

)

""")

conn.commit()

conn.close()

print("Database Created Successfully")