import polars as pl

# ── Polars LazyFrame — no data loaded until .collect() ────
lf = pl.scan_csv("data.csv")           # lazy read
result = (
    lf
    .filter(pl.col("revenue") > 1000)
    .group_by("city")
    .agg([
        pl.col("revenue").sum().alias("total"),
        pl.col("revenue").mean().alias("avg"),
        pl.col("user_id").n_unique().alias("users"),
    ])
    .sort("total", descending=True)
    .limit(10)
    .collect()                          # executes optimised plan
)

# ── Expressions ───────────────────────────────────────────
df.with_columns([
    pl.col("name").str.to_uppercase(),
    (pl.col("revenue") / pl.col("users")).alias("rev_per_user"),
    pl.when(pl.col("score") >= 90).then(pl.lit("A"))
      .when(pl.col("score") >= 80).then(pl.lit("B"))
      .otherwise(pl.lit("C")).alias("grade"),
    pl.col("created_at").dt.year().alias("year"),
])
df.select(pl.col("^rev.*$"))           # regex col select
df.select(pl.col(pl.Float64))          # all float64 cols

# ── join / cast ────────────────────────────────────────────
df.join(other, on="user_id", how="left")
df.cast({"revenue": pl.Float64, "id": pl.Int32})

# ── Streaming — larger than RAM ───────────────────────────
(pl.scan_parquet("data/*.parquet")
   .filter(pl.col("date") >= "2024-01-01")
   .group_by("country").agg(pl.col("revenue").sum())
   .collect(streaming=True))           # process in chunks, O(1) memory

# ── Dask — parallel pandas ────────────────────────────────
import dask.dataframe as dd

ddf = dd.read_parquet("data/*.parquet")     # lazy
result = ddf.groupby("city")["revenue"].sum().compute()  # triggers execution
ddf.map_partitions(my_func)                 # apply per partition
dd.from_pandas(df, npartitions=8)           # wrap existing pandas df

# Dask.distributed cluster
from dask.distributed import Client
client = Client("scheduler:8786")           # connect to cluster
client = Client()                           # local multi-process cluster