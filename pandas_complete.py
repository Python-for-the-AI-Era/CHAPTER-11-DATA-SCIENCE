import pandas as pd, numpy as np

# ── Reading ───────────────────────────────────────────────
df = pd.read_csv("data.csv",
    parse_dates=["created_at"],
    dtype={"user_id": np.int32},
    usecols=["user_id","revenue","city"],
    na_values=["N/A","null","-"],
    chunksize=50000,           # iterator over chunks
)
df = pd.read_parquet("data.parquet")    # preferred for large columnar data
df = pd.read_sql("SELECT ...", conn)
df = pd.read_json("data.json", orient="records")

# ── loc vs iloc ───────────────────────────────────────────
# loc: LABEL-based (column names, index labels)
df.loc[0:5]                  # rows 0..5 INCLUSIVE
df.loc[:, "revenue"]
df.loc[0:5, "city":"score"]  # label slice — both ends inclusive
df.loc[df["revenue"] > 1000, "name"]  # bool mask + col

# iloc: POSITION-based (0-indexed, exclusive end)
df.iloc[0:5]                 # rows 0..4
df.iloc[:, 0:3]              # first 3 columns
df.iloc[1::2]                # every other row

# ── Assignment — avoid SettingWithCopyWarning ─────────────
df["new"] = df["a"] + df["b"]                     # safe: new column
df.loc[df["score"] > 50, "grade"] = "A"           # safe: loc assignment
sub = df[df["active"]].copy()                     # explicit copy → safe
# NEVER: df[mask]["col"] = val  (chained indexing)

# ── String / datetime accessors ──────────────────────────
df["name"].str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
df["email"].str.split("@").str[1]    # domain from email
df["email"].str.contains(r"@gmail")
df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
df["year"] = df["created_at"].dt.year
df["weekday"] = df["created_at"].dt.day_name()
df["week"] = df["created_at"].dt.isocalendar().week

# ── Binning ───────────────────────────────────────────────
df["age_group"] = pd.cut(df["age"], bins=[0,18,35,60,120],
                          labels=["child","young","mid","senior"])
df["quartile"]  = pd.qcut(df["score"], q=4, labels=["Q1","Q2","Q3","Q4"])

# ── Missing data ─────────────────────────────────────────
df.isnull().sum()
df.dropna(subset=["email"])
df.dropna(how="all")
df.fillna({"age": df["age"].median(), "city": "Unknown"})
df.ffill(); df.bfill()
df.interpolate(method="linear")
df.isna().any(axis=1)          # rows with any NaN

# ── groupby ───────────────────────────────────────────────
g = df.groupby("city")
g["revenue"].agg(["sum","mean","count","std"])
g.agg(
    total_rev = ("revenue", "sum"),
    avg_rev   = ("revenue", "mean"),
    users     = ("user_id", "nunique"),
)
# transform — group stat added back to original rows
df["city_mean"] = df.groupby("city")["revenue"].transform("mean")
df["vs_mean"]   = df["revenue"] / df["city_mean"]
# filter — keep groups meeting condition
df.groupby("city").filter(lambda g: g["revenue"].sum() > 100_000)

# ── merge / join ──────────────────────────────────────────
pd.merge(users, orders, on="user_id", how="left",
         suffixes=("_u","_o"), validate="one_to_many")
pd.merge(df1, df2, left_on="id", right_on="user_id")
df1.join(df2, how="left")          # join on index
pd.concat([df1,df2], ignore_index=True)  # stack rows
pd.concat([df1,df2], axis=1)             # stack cols

# ── pivot / melt ──────────────────────────────────────────
df.pivot_table(values="revenue", index="month", columns="product",
               aggfunc="sum", fill_value=0, margins=True)
pd.melt(df, id_vars=["user_id"], value_vars=["q1","q2","q3"],
        var_name="quarter", value_name="revenue")

# ── Time series ───────────────────────────────────────────
df = df.set_index("created_at")
df.resample("D")["revenue"].sum()
df.resample("W-MON").agg({"revenue":"sum","users":"nunique"})
df["7d_avg"]  = df["revenue"].rolling(7, min_periods=1).mean()
df["7d_std"]  = df["revenue"].rolling(7).std()
df["ema"]     = df["revenue"].ewm(span=14).mean()
df["pct_chg"] = df["revenue"].pct_change()
df["lag_1"]   = df["revenue"].shift(1)

# ── Performance ───────────────────────────────────────────
df["city"] = df["city"].astype("category")   # 10x less memory for low cardinality
df["count"].astype("Int64")                  # nullable integer (capital I)
# Prefer vectorised ops over apply()
# Use parquet not CSV for large datasets
# Use chunked reading (chunksize=) for files > 500MB