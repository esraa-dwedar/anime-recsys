import argparse, math, time
from pyspark.sql import functions as F, Window
from common import get_spark
from prepare import prepare
import models

def evaluate(recs, preds, test, users, k, relevant_min):
    rel = test.filter(F.col("rating") >= relevant_min).select("user_id", "anime_id")
    n_rel = rel.groupBy("user_id").count().join(users, "user_id", "left_semi")
    w = Window.partitionBy("user_id").orderBy(F.desc("score"), "anime_id")
    hits = (recs.withColumn("pos", F.row_number().over(w))
            .join(rel, ["user_id", "anime_id"])
            .groupBy("user_id").agg(F.count("*").alias("h"),
                                    F.sum(1 / F.log2(F.col("pos") + 1)).alias("dcg")))
    idcg = F.expr(f"aggregate(sequence(1, least(count, {k})), 0D, (a, i) -> a + 1 / log2(i + 1))")
    r = (n_rel.join(hits, "user_id", "left").fillna(0, ["h", "dcg"])
         .agg(F.avg(F.col("h") / k), F.avg(F.col("h") / F.col("count")),
              F.avg(F.col("dcg") / idcg)).first())
    e = (preds.join(test, ["user_id", "anime_id"])
         .agg(F.sqrt(F.avg((F.col("pred") - F.col("rating")) ** 2)),
              F.avg(F.abs(F.col("pred") - F.col("rating")))).first())
    return dict(rmse=e[0], mae=e[1], precision=r[0], recall=r[1], ndcg=r[2])

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="data/raw")
    p.add_argument("--out", default="data/run_2m")
    p.add_argument("--target", type=int, default=2_000_000, help="ratings to sample")
    p.add_argument("--eval-users", type=int, default=3000)
    p.add_argument("--k", type=int, default=10)
    a = p.parse_args()
    spark = get_spark()
    spark.sparkContext.setCheckpointDir(f"{a.out}/checkpoints")

    t = time.time()
    n = prepare(spark, a.raw, a.out, a.target)
    timings = [("prepare", time.time() - t, n)]
    train = spark.read.parquet(f"{a.out}/train.parquet").cache()
    test_all = spark.read.parquet(f"{a.out}/test.parquet")
    items = spark.read.parquet(f"{a.out}/items.parquet")
    users = (test_all.filter("rating >= 7").select("user_id").distinct()
             .orderBy(F.xxhash64("user_id")).limit(a.eval_users).localCheckpoint())
    test = test_all.join(users, "user_id", "left_semi").cache()

    runs = {
        "Popularity": lambda: models.popularity(train, users, test, a.k),
        "Item-based CF": lambda: models.item_cf(train, users, test, a.k),
        "ALS": lambda: models.als(train, users, test, a.k),
        "Content-based": lambda: models.content(items, train, users, test, a.k),
    }
    rows = []
    for i, (name, fn) in enumerate(runs.items()):
        t = time.time()
        recs, preds = fn()
        recs = recs.localCheckpoint()
        m = evaluate(recs, preds, test, users, a.k, 7)
        timings.append((name, time.time() - t, n))
        rows.append(dict(model=name, **m))
        recs.write.mode("overwrite").parquet(f"{a.out}/recs/model={i}")
        print(name, {key: round(v, 4) for key, v in m.items()}, flush=True)
    def save(records, name):
        df = None
        for rec in records:
            row = spark.range(1).select(*[F.lit(v).alias(c) for c, v in rec.items()])
            df = row if df is None else df.unionByName(row)
        df.write.mode("overwrite").parquet(f"{a.out}/{name}")

    save(rows, "metrics.parquet")
    save([dict(step=s, seconds=t, ratings=c) for s, t, c in timings], "timings.parquet")
    spark.stop()

if __name__ == "__main__":
    main()
