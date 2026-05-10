import numpy as np

# ── dtype — memory determines everything ─────────────────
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
# Mismatched layouts cause cache misses → slow

# ── Creating arrays ───────────────────────────────────────
np.zeros((3,4))                           # zeros
np.ones((2,3), dtype=int)                # ones
np.full((3,3), 7.5)                      # constant fill
np.eye(4)                                # identity
np.empty((100,100))                      # uninitialised! NOT zero
np.arange(0, 10, 0.5)                    # float range
np.linspace(0, 1, 100)                   # 100 evenly-spaced values
np.logspace(0, 3, 10)                    # 10^0 … 10^3
np.geomspace(1, 1000, 10)               # geometric spacing
rng = np.random.default_rng(42)          # new recommended RNG
rng.normal(0, 1, (100,10))
rng.integers(0, 100, (5,5))
rng.choice(items, size=20, replace=False)

# ── Indexing — every form ─────────────────────────────────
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

# ── Broadcasting rules ────────────────────────────────────
# 1: Prepend 1s to smaller shape
# 2: Size-1 dims stretched to match
# 3: Incompatible non-1 dims → error
row = np.arange(4).reshape(1,4)     # (1,4)
col = np.arange(3).reshape(3,1)     # (3,1)
grid = row + col                    # (3,4) outer sum — no loops!
a = np.ones((5,3,4))
b = np.ones((3,1))                  # b treated as (1,3,1) → (5,3,4)

# ── Universal functions ───────────────────────────────────
np.sqrt(a);  np.exp(a);  np.log(a);  np.log2(a);  np.log10(a)
np.sin(a);   np.cos(a);  np.abs(a)
np.maximum(a, b)                    # element-wise max of two arrays
np.clip(a, 0, 1)                    # clamp
np.sign(a)                          # -1, 0, or +1
np.floor(a);  np.ceil(a);  np.round(a, 2)

# ── Linear algebra ────────────────────────────────────────
a @ b                               # matrix multiply (preferred over np.dot)
np.dot(a, b)                        # same for 2D
np.linalg.inv(A)                    # inverse
np.linalg.det(A)                    # determinant
eigenvalues, eigenvectors = np.linalg.eig(A)
U, S, Vt = np.linalg.svd(A)       # singular value decomposition
x = np.linalg.solve(A, b)          # solve Ax=b
np.linalg.norm(v)                   # Euclidean norm
np.linalg.norm(a, axis=1)          # row norms

# ── Aggregations ─────────────────────────────────────────
a.sum(axis=0)        # column sums
a.sum(axis=1)        # row sums
a.cumsum(axis=1)     # cumulative sum along rows
a.mean();  a.std();  a.var()
a.min();   a.max()
a.argmin(); a.argmax()               # index of min/max
a.argmin(axis=0)                     # per column
np.percentile(a, [25,50,75])
np.unique(a, return_counts=True)     # unique + counts

# ── Reshaping ─────────────────────────────────────────────
a.reshape(6,2)               # must be compatible
a.reshape(-1,2)              # infer first dim
a.flatten()                  # 1D copy
a.ravel()                    # 1D view (no copy if possible)
a.T                          # transpose (view)
np.expand_dims(a, axis=0)   # add dim
np.squeeze(a)                # remove length-1 dims
np.concatenate([a,b], axis=0)
np.vstack([a,b]); np.hstack([a,b]); np.stack([a,b], axis=2)
np.split(a, 3, axis=0)