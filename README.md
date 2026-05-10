# CHAPTER 11 — DATA SCIENCE

A comprehensive collection of Python data science examples covering NumPy, pandas, Polars, and Dask for efficient data manipulation and analysis.

## 📁 Project Structure

```
CHAPTER 11 — DATA SCIENCE/
├── numpy_complete.py        # NumPy fundamentals and advanced operations
├── pandas_complete.py       # pandas data manipulation and analysis
├── polars_dask.py          # Modern dataframes and distributed computing
└── README.md               # This file
```

## 🚀 Features

### Core Data Science Libraries
- **NumPy**: High-performance numerical computing and array operations
- **pandas**: Data manipulation, analysis, and time series
- **Polars**: Fast, memory-efficient dataframes with lazy evaluation
- **Dask**: Distributed computing for large datasets

### Key Concepts Covered
- **Array Operations**: Broadcasting, ufuncs, linear algebra
- **Data Manipulation**: Indexing, grouping, merging, reshaping
- **Performance Optimization**: Memory management, vectorization
- **Large Scale Processing**: Lazy evaluation, distributed computing

## 📋 Usage Examples

### NumPy Fundamentals (`numpy_complete.py`)
```python
import numpy as np

# dtype — memory determines everything
a = np.array([1,2,3], dtype=np.int32)          # 4 bytes/element
b = np.array([1.0],   dtype=np.float32)        # half vs float64
a.dtype       # dtype('int32')
a.itemsize    # bytes per element: 4
a.nbytes      # total: size * itemsize
a.astype(np.float64)   # cast — creates new array

# strides — bytes to advance per axis
a = np.ones((3,4))
a.strides      # (32, 8) — 32 bytes to next row, 8 to next col (float64)
# C order: row-major (default). Fortran order: column-major.

# Creating arrays
np.zeros((3,4))                           # zeros
np.ones((2,3), dtype=int)                # ones
np.full((3,3), 7.5)                      # constant fill
np.eye(4)                                # identity
np.empty((100,100))                      # uninitialised! NOT zero
np.arange(0, 10, 0.5)                    # float range
np.linspace(0, 1, 100)                   # 100 evenly-spaced values

# Random generation (new recommended RNG)
rng = np.random.default_rng(42)
rng.normal(0, 1, (100,10))
rng.integers(0, 100, (5,5))
rng.choice(items, size=20, replace=False)

# Indexing — every form
a = np.arange(12).reshape(3,4)

# Basic
a[1]            # row 1 → [4,5,6,7]
a[1,2]          # element at (1,2) → 6
a[1:3, 0:2]     # slice block
a[:, 1]         # all rows, col 1
a[..., -1]      # last col — works for any dims

# Boolean
a[a > 5]                        # flat array of elements
mask = (a > 2) & (a < 8)
a[mask] = 0                     # in-place conditional
np.where(a > 5, a, -1)         # conditional element-wise

# Fancy (array of indices)
a[[0, 2]]                       # rows 0 and 2
a[[0,1], [1,3]]                 # elements at (0,1),(1,3)
idx = np.argsort(a[:,0])        # sort rows by col 0
a[idx]

# Broadcasting rules
# 1: Prepend 1s to smaller shape
# 2: Size-1 dims stretched to match
# 3: Incompatible non-1 dims → error
row = np.arange(4).reshape(1,4)     # (1,4)
col = np.arange(3).reshape(3,1)     # (3,1)
grid = row + col                    # (3,4) outer sum — no loops!

# Universal functions
np.sqrt(a);  np.exp(a);  np.log(a);  np.log2(a);  np.log10(a)
np.sin(a);   np.cos(a);  np.abs(a)
np.maximum(a, b)                    # element-wise max of two arrays
np.clip(a, 0, 1)                    # clamp
np.sign(a)                          # -1, 0, or +1

# Linear algebra
a @ b                               # matrix multiply (preferred)
np.linalg.inv(A)                    # inverse
np.linalg.det(A)                    # determinant
eigenvalues, eigenvectors = np.linalg.eig(A)
U, S, Vt = np.linalg.svd(A)       # singular value decomposition
x = np.linalg.solve(A, b)          # solve Ax=b
np.linalg.norm(v)                   # Euclidean norm

# Aggregations
a.sum(axis=0)        # column sums
a.sum(axis=1)        # row sums
a.cumsum(axis=1)     # cumulative sum along rows
a.mean();  a.std();  a.var()
a.min();   a.max()
a.argmin(); a.argmax()               # index of min/max
np.percentile(a, [25,50,75])
np.unique(a, return_counts=True)     # unique + counts

# Reshaping
a.reshape(6,2)               # must be compatible
a.reshape(-1,2)              # infer first dim
a.flatten()                  # 1D copy
a.ravel()                    # 1D view (no copy if possible)
a.T                          # transpose (view)
np.expand_dims(a, axis=0)   # add dim
np.squeeze(a)                # remove length-1 dims
np.concatenate([a,b], axis=0)
np.vstack([a,b]); np.hstack([a,b]); np.stack([a,b], axis=2)
```

### pandas Data Manipulation (`pandas_complete.py`)
```python
import pandas as pd, numpy as np

# Reading data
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

# loc vs iloc
# loc: LABEL-based (column names, index labels)
df.loc[0:5]                  # rows 0..5 INCLUSIVE
df.loc[:, "revenue"]
df.loc[0:5, "city":"score"]  # label slice — both ends inclusive
df.loc[df["revenue"] > 1000, "name"]  # bool mask + col

# iloc: POSITION-based (0-indexed, exclusive end)
df.iloc[0:5]                 # rows 0..4
df.iloc[:, 0:3]              # first 3 columns
df.iloc[1::2]                # every other row

# Assignment — avoid SettingWithCopyWarning
df["new"] = df["a"] + df["b"]                     # safe: new column
df.loc[df["score"] > 50, "grade"] = "A"           # safe: loc assignment
sub = df[df["active"]].copy()                     # explicit copy → safe
# NEVER: df[mask]["col"] = val  (chained indexing)

# String / datetime accessors
df["name"].str.strip().str.lower().str.replace(r"\s+", "_", regex=True)
df["email"].str.split("@").str[1]    # domain from email
df["email"].str.contains(r"@gmail")
df["created_at"] = pd.to_datetime(df["created_at"], utc=True)
df["year"] = df["created_at"].dt.year
df["weekday"] = df["created_at"].dt.day_name()
df["week"] = df["created_at"].dt.isocalendar().week

# Binning
df["age_group"] = pd.cut(df["age"], bins=[0,18,35,60,120],
                          labels=["child","young","mid","senior"])
df["quartile"]  = pd.qcut(df["score"], q=4, labels=["Q1","Q2","Q3","Q4"])

# Missing data
df.isnull().sum()
df.dropna(subset=["email"])
df.dropna(how="all")
df.fillna({"age": df["age"].median(), "city": "Unknown"})
df.ffill(); df.bfill()
df.interpolate(method="linear")
df.isna().any(axis=1)          # rows with any NaN

# groupby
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

# merge / join
pd.merge(users, orders, on="user_id", how="left",
         suffixes=("_u","_o"), validate="one_to_many")
pd.merge(df1, df2, left_on="id", right_on="user_id")
df1.join(df2, how="left")          # join on index
pd.concat([df1,df2], ignore_index=True)  # stack rows
pd.concat([df1,df2], axis=1)             # stack cols

# pivot / melt
df.pivot_table(values="revenue", index="month", columns="product",
               aggfunc="sum", fill_value=0, margins=True)
pd.melt(df, id_vars=["user_id"], value_vars=["q1","q2","q3"],
        var_name="quarter", value_name="revenue")

# Time series
df = df.set_index("created_at")
df.resample("D")["revenue"].sum()
df.resample("W-MON").agg({"revenue":"sum","users":"nunique"})
df["7d_avg"]  = df["revenue"].rolling(7, min_periods=1).mean()
df["7d_std"]  = df["revenue"].rolling(7).std()
df["ema"]     = df["revenue"].ewm(span=14).mean()
df["pct_chg"] = df["revenue"].pct_change()
df["lag_1"]   = df["revenue"].shift(1)

# Performance
df["city"] = df["city"].astype("category")   # 10x less memory for low cardinality
df["count"].astype("Int64")                  # nullable integer (capital I)
# Prefer vectorised ops over apply()
# Use parquet not CSV for large datasets
# Use chunked reading (chunksize=) for files > 500MB
```

### Modern Dataframes (`polars_dask.py`)
```python
import polars as pl

# Polars LazyFrame — no data loaded until .collect()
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

# Expressions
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

# join / cast
df.join(other, on="user_id", how="left")
df.cast({"revenue": pl.Float64, "id": pl.Int32})

# Streaming — larger than RAM
(pl.scan_parquet("data/*.parquet")
   .filter(pl.col("date") >= "2024-01-01")
   .group_by("country").agg(pl.col("revenue").sum())
   .collect(streaming=True))           # process in chunks, O(1) memory

# Dask — parallel pandas
import dask.dataframe as dd

ddf = dd.read_parquet("data/*.parquet")     # lazy
result = ddf.groupby("city")["revenue"].sum().compute()  # triggers execution
ddf.map_partitions(my_func)                 # apply per partition
dd.from_pandas(df, npartitions=8)           # wrap existing pandas df

# Dask.distributed cluster
from dask.distributed import Client
client = Client("scheduler:8786")           # connect to cluster
client = Client()                           # local multi-process cluster
```

## 🛠️ Requirements

### Core Data Science
- **NumPy**: `pip install numpy`
- **pandas**: `pip install pandas`
- **Polars**: `pip install polars`
- **Dask**: `pip install dask[complete]`

### Optional Dependencies
- **pyarrow**: `pip install pyarrow` (for parquet support)
- **fastparquet**: `pip install fastparquet` (alternative parquet engine)
- **sqlalchemy**: `pip install sqlalchemy` (for SQL reading)

### Development
- **jupyter**: `pip install jupyterlab`
- **matplotlib**: `pip install matplotlib`
- **seaborn**: `pip install seaborn`

## 📚 Learning Objectives

This codebase demonstrates:

1. **NumPy Mastery**: Array operations, broadcasting, linear algebra
2. **pandas Expertise**: Data manipulation, time series, performance optimization
3. **Modern Dataframes**: Polars lazy evaluation and Dask distributed computing
4. **Performance Optimization**: Memory management, vectorization, chunked processing
5. **Data Analysis Patterns**: Grouping, merging, pivoting, aggregation
6. **Large Scale Computing**: Handling datasets larger than RAM

## 🔧 Getting Started

1. Install core dependencies:
   ```bash
   pip install numpy pandas polars dask[complete] pyarrow
   pip install jupyterlab matplotlib seaborn
   ```

2. Run individual examples:
   ```bash
   python numpy_complete.py
   python pandas_complete.py
   python polars_dask.py
   ```

3. Start Jupyter for interactive exploration:
   ```bash
   jupyter lab
   ```

## 📖 Best Practices Covered

- **Memory Efficiency**: Use appropriate dtypes and categorical data
- **Vectorization**: Prefer vectorized operations over loops
- **Lazy Evaluation**: Use Polars LazyFrames for optimization
- **Chunked Processing**: Handle large datasets with chunksize
- **File Formats**: Use parquet instead of CSV for better performance
- **Indexing**: Master loc vs iloc for safe data access
- **Performance**: Avoid chained indexing and SettingWithCopyWarning

## 🚀 Advanced Topics

- **Broadcasting**: NumPy's powerful array broadcasting rules
- **Expression API**: Polars' composable expressions
- **Distributed Computing**: Dask clusters for parallel processing
- **Time Series**: Resampling, rolling windows, and lag features
- **Memory Mapping**: Working with datasets larger than RAM
- **Query Optimization**: Polars' automatic query planning

## 🤝 Contributing

This is an educational repository. Feel free to:
- Add more data science examples and patterns
- Improve performance benchmarks
- Add visualization examples
- Update documentation with additional use cases
- Share optimization techniques

---

*Part of a larger educational series on Python data science and analysis.*

