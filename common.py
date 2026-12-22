from pyspark.sql import SparkSession

def get_spark():
    spark = (SparkSession.builder.appName("anime-recsys").master("local[*]")
             .config("spark.driver.memory", "8g")
             .config("spark.local.dir", "D:/spark-temp")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark
