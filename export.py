"""Export every finished run in data/ to CSV files in results/."""
import csv, glob, os
from pyspark.sql import functions as F, Window
from common import get_spark

NAMES = ["Popularity", "Item-based CF", "ALS", "Content-based"]
SAMPLE_USERS = 20   # users shown in recommendations.csv

def save(name, header, rows):
    with open(f"results/{name}", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"results/{name}: {len(rows)} rows")

def main():
    runs = sorted(os.path.dirname(p) for p in glob.glob("data/*/metrics.parquet"))
    if not runs:
        raise SystemExit("No finished runs found in data/")
    spark = get_spark()
    os.makedirs("results", exist_ok=True)
    comparison, timings, insights, dist, top, recs = [], [], [], [], [], []

    for path in runs:
        run = os.path.basename(path)
        read = lambda name: spark.read.parquet(f"{path}/{name}")
        times = {r["step"]: r for r in read("timings.parquet").collect()}
        timings += [[run, s, round(r["seconds"], 1), r["ratings"]] for s, r in times.items()]
        metrics = {r["model"]: r for r in read("metrics.parquet").collect()}
        for m in NAMES:
            r = metrics[m]
            comparison.append([run, m] + [round(r[c], 4) for c in
                              ("rmse", "mae", "precision", "recall", "ndcg")]
                              + [round(times[m]["seconds"], 1)])

        train, test, items = read("train.parquet"), read("test.parquet"), read("items.parquet")
        both = train.unionByName(test)
        n, users, anime = both.agg(F.count("*"), F.countDistinct("user_id"),
                                   F.countDistinct("anime_id")).first()
        insights.append([run, n, train.count(), test.count(), users, anime,
                         round(n / users, 1), round(100 * (1 - n / (users * anime)), 3),
                         round(both.agg(F.avg("rating")).first()[0], 3)])
        dist += [[run, r["rating"], r["count"]] for r in
                 both.groupBy("rating").count().orderBy("rating").collect()]
        best = (both.groupBy("anime_id").agg(F.count("*").alias("n"), F.avg("rating").alias("avg"))
                .join(items, "anime_id").orderBy(F.desc("n"), "anime_id").limit(20))
        top += [[run, r["name"], r["n"], round(r["avg"], 2), r["genres"]] for r in best.collect()]

        sample = (read("recs/model=0").select("user_id").distinct()
                  .orderBy("user_id").limit(SAMPLE_USERS))
        for i, m in enumerate(NAMES):
            # each model is read separately because score types differ
            w = Window.partitionBy("user_id").orderBy(F.desc("score"), "anime_id")
            ranked = (read(f"recs/model={i}").join(sample, "user_id", "left_semi")
                      .withColumn("rank", F.row_number().over(w))
                      .join(items, "anime_id").orderBy("user_id", "rank"))
            recs += [[run, m, r["user_id"], r["rank"], r["name"], r["genres"]]
                     for r in ranked.collect()]

    save("comparison.csv", ["run", "model", "rmse", "mae", "precision_at_10",
                            "recall_at_10", "ndcg_at_10", "seconds"], comparison)
    save("timings.csv", ["run", "step", "seconds", "ratings"], timings)
    save("data_insights.csv", ["run", "ratings", "train", "test", "users", "anime",
                               "ratings_per_user", "sparsity_percent", "mean_rating"], insights)
    save("rating_distribution.csv", ["run", "rating", "count"], dist)
    save("top_anime.csv", ["run", "anime", "ratings", "mean_rating", "genres"], top)
    save("recommendations.csv", ["run", "model", "user_id", "rank", "anime", "genres"], recs)
    spark.stop()

if __name__ == "__main__":
    main()
