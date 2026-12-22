"""CSV -> Parquet, sample whole users, clean, per-user 80/20 split."""
from pyspark.sql import functions as F, Window

SEED = 42

def prepare(spark, raw, out, target):
    full = f"{out}/../ratings_full.parquet"
    (spark.read.csv(f"{raw}/rating_complete.csv", header=True,
                    schema="user_id INT, anime_id INT, rating INT")
        .write.mode("overwrite").parquet(full))
    ratings = spark.read.parquet(full)

    def read(name):
        return spark.read.csv(f"{raw}/{name}", header=True, multiLine=True,
                              escape='"')
    meta = read("anime.csv").select(
        F.col("MAL_ID").cast("int").alias("anime_id"),
        F.col("Name").alias("name"), F.col("Genres").alias("genres"))
    syn = read("anime_with_synopsis.csv")
    syn = syn.select(F.col("MAL_ID").cast("int").alias("anime_id"),
                     F.col(syn.columns[-1]).alias("synopsis"))
    items = (meta.join(syn, "anime_id", "left")
             .fillna({"genres": "", "synopsis": ""})
             .filter(~F.col("genres").contains("Hentai")))
    items.write.mode("overwrite").parquet(f"{out}/items.parquet")

    ratings = (ratings.dropna().dropDuplicates(["user_id", "anime_id"])
               .filter(F.col("rating").between(1, 10))
               .join(items.select("anime_id"), "anime_id", "left_semi"))
    users = ratings.groupBy("user_id").count().filter("count >= 20")
    total = users.agg(F.sum("count")).first()[0]
    frac = min(1.0, target / total)
    # hash-based sampling: same users on every run, full history kept
    users = users.filter(F.pmod(F.xxhash64("user_id", F.lit(SEED)), F.lit(1000000))
                         < int(frac * 1000000))
    data = ratings.join(users.select("user_id"), "user_id", "left_semi")

    w = Window.partitionBy("user_id").orderBy(F.xxhash64("user_id", "anime_id", F.lit(SEED)))
    data = data.withColumn("r", F.percent_rank().over(w)).cache()
    data.filter("r < 0.8").drop("r").write.mode("overwrite").parquet(f"{out}/train.parquet")
    data.filter("r >= 0.8").drop("r").write.mode("overwrite").parquet(f"{out}/test.parquet")
    n = data.count()
    data.unpersist()
    return n
