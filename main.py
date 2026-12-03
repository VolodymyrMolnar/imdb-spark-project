import os
import sys
import platform
from pyspark.sql import SparkSession

from data_loader import get_imdb_dataframes
from data_visualizer import plot_movies_per_year, plot_ratings_distribution
from data_preprocessor import clean_basics, clean_ratings, print_statistics
from ml_analyzer import run_ml_analysis

if platform.system() == "Windows":
    os.environ['PYSPARK_PYTHON'] = sys.executable
    os.environ['PYSPARK_DRIVER_PYTHON'] = sys.executable
    os.environ['JAVA_HOME'] = r'C:\Progra~1\Java\jre1.8.0_51'
    os.environ['HADOOP_HOME'] = r'C:\hadoop'
    DATA_DIR = r"D:\educ\6term\data"
    OUT_DIR = "."
else:
    DATA_DIR = "/data"
    OUT_DIR = "/data"

spark = (
    SparkSession.builder
    .appName("IMDB_Pipeline")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

try:
    df_basics_raw, df_ratings_raw = get_imdb_dataframes(spark, DATA_DIR)

    print("\n--- ЕТАП 2: ПОПЕРЕДНЯ ОБРОБКА (Очищення) ---")
    df_basics_clean = clean_basics(df_basics_raw)
    df_ratings_clean = clean_ratings(df_ratings_raw)
    print_statistics(df_basics_clean, df_ratings_clean)

    print("\n--- ЕТАП 3: МАШИННЕ НАВЧАННЯ ---")
    run_ml_analysis(df_basics_clean, df_ratings_clean, OUT_DIR)

    print("\nВсі операції завершено успішно!")

    # ТРАНСФОРМАЦІЯ
    print("\n--- ЕТАП 3: ТРАНСФОРМАЦІЯ ТА АНАЛІТИКА ---")

    execute_business_queries(df_basics_clean, df_ratings_clean, OUT_DIR)

    print("\n" + "=" * 50)
    print("ВИКОНАНО УСПІШНО!")
    print("=" * 50)
finally:
    spark.stop()