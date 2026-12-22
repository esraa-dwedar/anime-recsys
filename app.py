import streamlit as st
from pyspark.sql import functions as F
from common import get_spark

NAMES = ["Popularity", "Item-based CF", "ALS", "Content-based"]
spark = get_spark()
out = st.sidebar.text_input("Run folder", "data/run_2m")

def rows(df):
    return [r.asDict() for r in df.collect()]

def read(name):
    return spark.read.parquet(f"{out}/{name}")

st.title("Anime Recommender")
t1, t2, t3 = st.tabs(["Comparison", "Data insights", "Recommendations"])
with t1:
    st.dataframe(rows(read("metrics.parquet").select("model", "rmse", "mae", "precision", "recall", "ndcg")))
    st.subheader("Time per step (seconds)")
    st.dataframe(rows(read("timings.parquet")))
with t2:
    train = read("train.parquet")
    st.metric("Training ratings", f"{train.count():,}")
    st.bar_chart(rows(train.groupBy("rating").count().orderBy("rating")), x="rating", y="count")
    top = train.groupBy("anime_id").count().orderBy(F.desc("count")).limit(15)
    st.dataframe(rows(top.join(read("items.parquet"), "anime_id").select("name", "count").orderBy(F.desc("count"))))
with t3:
    uid = st.selectbox("User", [r[0] for r in read("recs").select("user_id").distinct().orderBy("user_id").limit(200).collect()])
    model = st.selectbox("Model", NAMES)
    items = read("items.parquet").select("anime_id", "name", "genres")
    st.subheader("Already liked")
    st.dataframe(rows(read("train.parquet").filter(F.col("user_id") == uid).orderBy(F.desc("rating")).limit(10).join(items, "anime_id").select("name", "genres", "rating")))
    st.subheader("Recommended")
    r = read(f"recs/model={NAMES.index(model)}").filter(F.col("user_id") == uid)
    st.dataframe(rows(r.join(items, "anime_id").orderBy(F.desc("score")).select("name", "genres")))
