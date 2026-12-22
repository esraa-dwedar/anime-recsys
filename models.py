"""Each model returns (recs: user_id, anime_id, score ; preds: user_id, anime_id, pred)."""
from pyspark.sql import functions as F, Window
from pyspark.ml.recommendation import ALS

def top_n(df, col, n):
    w = Window.partitionBy("user_id").orderBy(F.desc(col), "anime_id")
    return df.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= n).drop("rk")

def popularity(train, users, test, k):
    mu = train.agg(F.avg("rating")).first()[0]
    stats = train.groupBy("anime_id").agg(F.count("*").alias("n"), F.sum("rating").alias("s"))
    best = stats.orderBy(F.desc("n"), "anime_id").limit(500)
    cand = users.crossJoin(F.broadcast(best.select("anime_id", F.col("n").alias("score"))))
    recs = top_n(cand.join(train, ["user_id", "anime_id"], "left_anti"), "score", k)
    damped = stats.select("anime_id", ((F.col("s") + 50 * mu) / (F.col("n") + 50)).alias("pred"))
    preds = test.join(damped, "anime_id", "left").fillna({"pred": mu})
    return recs, preds.select("user_id", "anime_id", "pred")

def _from_neighbours(sims, train, users, test, k):
    """Shared scoring for item-CF and content. sims: anime_id, other, sim."""
    means = train.groupBy("user_id").agg(F.avg("rating").alias("mean"))
    hist = (train.join(users, "user_id", "left_semi").join(means, "user_id")
            .select("user_id", F.col("anime_id").alias("other"), "mean",
                    (F.col("rating") - F.col("mean")).alias("dev")))
    joined = hist.join(sims, "other")
    # recommend from liked items only (rated at or above the user's own mean)
    cand = (joined.filter("dev >= 0").groupBy("user_id", "anime_id")
            .agg(F.sum(F.col("sim") * (1 + F.col("dev"))).alias("score")))
    recs = top_n(cand.join(train, ["user_id", "anime_id"], "left_anti"), "score", k)
    est = (joined.join(test.select("user_id", "anime_id"), ["user_id", "anime_id"], "left_semi")
           .groupBy("user_id", "anime_id")
           .agg((F.sum(F.col("sim") * F.col("dev")) / F.sum("sim")).alias("delta")))
    preds = (test.join(means, "user_id").join(est, ["user_id", "anime_id"], "left")
             .select("user_id", "anime_id",
                     (F.col("mean") + F.coalesce("delta", F.lit(0.0))).alias("pred")))
    return recs, preds

def item_cf(train, users, test, k, min_item=50, min_common=10, cap=100, neighbours=50):
    means = train.groupBy("user_id").agg(F.avg("rating").alias("m"))
    popular = train.groupBy("anime_id").count().filter(F.col("count") >= min_item)
    d = (train.join(popular, "anime_id", "left_semi").join(means, "user_id")
         .select("user_id", "anime_id", (F.col("rating") - F.col("m")).alias("d")))
    # cap history per user so the self-join stays bounded
    w = Window.partitionBy("user_id").orderBy(F.xxhash64("anime_id"))
    d = d.withColumn("rn", F.row_number().over(w)).filter(F.col("rn") <= cap).drop("rn")
    pairs = d.join(d.toDF("user_id", "other", "d2"), "user_id").filter("anime_id != other")
    sims = (pairs.groupBy("anime_id", "other").agg(
                F.sum(F.col("d") * F.col("d2")).alias("dot"),
                F.sum(F.col("d") ** 2).alias("a"), F.sum(F.col("d2") ** 2).alias("b"),
                F.count("*").alias("c"))
            .filter((F.col("c") >= min_common) & (F.col("dot") > 0))
            .select("anime_id", "other",
                    (F.col("dot") / F.sqrt(F.col("a") * F.col("b"))
                     * F.col("c") / (F.col("c") + 50)).alias("sim")))
    w = Window.partitionBy("anime_id").orderBy(F.desc("sim"), "other")
    sims = sims.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= neighbours).drop("rk")
    return _from_neighbours(sims.localCheckpoint(), train, users, test, k)

def content(items, train, users, test, k, neighbours=50):
    words = F.split(F.lower(F.regexp_replace("synopsis", "[^A-Za-z]+", " ")), " ")
    genres = F.split(F.lower(F.regexp_replace("genres", " ", "")), ",")
    terms = (items.select("anime_id", F.explode(words).alias("t"))
             .filter(F.length("t") > 3)
             .unionByName(items.select("anime_id", F.explode(genres).alias("g"))
                          .filter("g != ''")
                          .select("anime_id", F.concat(F.lit("g_"), "g").alias("t"))))
    n = items.count()
    tf = terms.groupBy("anime_id", "t").count()
    df = tf.groupBy("t").agg(F.count("*").alias("df"))
    # drop very common terms (stop words); genres are always kept and boosted
    df = df.filter((F.col("df") >= 2) & (F.col("t").startswith("g_") | (F.col("df") <= 0.1 * n)))
    v = tf.join(df, "t").withColumn(
        "w", (1 + F.log("count")) * F.log(F.lit(n) / F.col("df"))
        * F.when(F.col("t").startswith("g_"), 3.0).otherwise(1.0))
    norm = v.groupBy("anime_id").agg(F.sqrt(F.sum(F.col("w") ** 2)).alias("len"))
    v = v.join(norm, "anime_id").select("anime_id", "t", (F.col("w") / F.col("len")).alias("w"))
    # only recommend items that people have actually rated in train
    seen = train.select("anime_id").distinct()
    v = v.join(seen, "anime_id", "left_semi")
    sims = (v.join(v.toDF("other", "t", "w2"), "t").filter("anime_id != other")
            .groupBy("anime_id", "other").agg(F.sum(F.col("w") * F.col("w2")).alias("sim"))
            .filter("sim > 0.05"))
    w = Window.partitionBy("other").orderBy(F.desc("sim"), "anime_id")
    sims = sims.withColumn("rk", F.row_number().over(w)).filter(F.col("rk") <= neighbours).drop("rk")
    return _from_neighbours(sims.localCheckpoint(), train, users, test, k)

def als(train, users, test, k):
    base = dict(userCol="user_id", itemCol="anime_id", ratingCol="rating",
                seed=42, coldStartStrategy="nan")
    explicit = ALS(rank=20, maxIter=10, regParam=0.1, **base).fit(train)
    mu = train.agg(F.avg("rating")).first()[0]
    preds = (explicit.transform(test)
             .select("user_id", "anime_id", F.col("prediction").alias("pred"))
             .fillna({"pred": mu}).na.replace(float("nan"), mu, "pred"))
    # implicit-feedback ALS ranks far better for top-N than predicted ratings
    implicit = ALS(rank=32, maxIter=10, regParam=0.1, alpha=10.0,
                   implicitPrefs=True, **base).fit(train)
    raw = implicit.recommendForUserSubset(users, 300)
    raw = raw.select("user_id", F.explode("recommendations").alias("x")).select(
        "user_id", "x.anime_id", F.col("x.rating").alias("score"))
    recs = top_n(raw.join(train, ["user_id", "anime_id"], "left_anti"), "score", k)
    return recs, preds
