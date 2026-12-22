"""Charts for every finished run, plus comparisons across runs.
Spark does the data processing; matplotlib only draws."""
import csv, glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyspark.sql import functions as F
from common import get_spark

def chart(path, title, xlabel, ylabel, draw):
    plt.figure(figsize=(8, 5)); draw()
    plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel); plt.tight_layout()
    plt.savefig(path, dpi=200); plt.close()

def analyse(spark, run):
    name = os.path.basename(run)
    out = f"eda/{name}"
    os.makedirs(out, exist_ok=True)
    read = lambda n: spark.read.parquet(f"{run}/{n}.parquet")
    data = read("train").unionByName(read("test")).cache()
    items = read("items")
    stats = {"run": name}

    r = data.groupBy("rating").count().orderBy("rating").collect()
    chart(f"{out}/1_ratings.png", f"Rating distribution ({name})", "Rating", "Count",
          lambda: plt.bar([x["rating"] for x in r], [x["count"] for x in r]))

    def histogram(key, file, title, xlabel, ylabel):
        counts = data.groupBy(key).count()
        s = counts.agg(F.percentile_approx("count", 0.5), F.avg("count"), F.max("count"),
                       F.avg((F.col("count") < 50).cast("int"))).first()
        stats.update({f"{key}_median": s[0], f"{key}_mean": round(s[1], 1),
                      f"{key}_max": s[2], f"{key}_under_50_pct": round(100 * s[3], 1)})
        values = [x[0] for x in counts.select(F.log10("count")).collect()]
        chart(f"{out}/{file}.png", f"{title} ({name})", xlabel, ylabel, lambda: plt.hist(values, bins=40))

    histogram("user_id", "2_user_activity", "Ratings per user", "log10(ratings)", "Users")
    histogram("anime_id", "3_long_tail", "Ratings per anime", "log10(ratings)", "Anime")

    pop = [x[0] for x in data.groupBy("anime_id").count().orderBy(F.desc("count")).select("count").collect()]
    top10 = sum(pop[:max(1, len(pop) // 10)]) / sum(pop)
    stats["top10pct_anime_share_pct"] = round(100 * top10, 1)

    g = (items.join(data.select("anime_id").distinct(), "anime_id", "left_semi")
         .select(F.explode(F.split("genres", ",\\s*")).alias("genre"))
         .groupBy("genre").count().orderBy(F.desc("count")).limit(15).collect())[::-1]
    chart(f"{out}/4_genres.png", f"Most common genres ({name})", "Anime", "",
          lambda: plt.barh([x["genre"] for x in g], [x["count"] for x in g]))
    data.unpersist()
    print(stats, flush=True)
    return stats

def load(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def compare():
    """Model scores and times against data size, from the exported CSV files."""
    times = load("results/timings.csv")
    size = {t["run"]: int(t["ratings"]) / 1e6 for t in times}
    runs = sorted(size, key=size.get)
    scores = load("results/comparison.csv")

    def lines(rows, key, column):
        def draw():
            for m in dict.fromkeys(r[key] for r in rows):
                v = {r["run"]: float(r[column]) for r in rows if r[key] == m}
                plt.plot([size[x] for x in runs if x in v], [v[x] for x in runs if x in v],
                         marker="o", label=m)
            plt.xscale("log")
            plt.xticks([size[x] for x in runs], [f"{size[x]:.0f}M" for x in runs])
            plt.minorticks_off(); plt.legend()
        return draw

    for c in ["rmse", "mae", "precision_at_10", "recall_at_10", "ndcg_at_10"]:
        chart(f"eda/compare_{c}.png", f"{c} by data size", "Ratings", c,
              lines(scores, "model", c))
    chart("eda/compare_time.png", "Time by data size", "Ratings", "Seconds",
          lines(times, "step", "seconds"))

def main():
    runs = sorted(os.path.dirname(p) for p in glob.glob("data/*/metrics.parquet"))
    spark = get_spark()
    summary = [analyse(spark, run) for run in runs]
    spark.stop()
    with open("eda/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader(); w.writerows(summary)
    compare()

if __name__ == "__main__":
    main()
