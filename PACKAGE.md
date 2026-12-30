# XGBlood

CPU inference for trusted scalar-leaf XGBoost tree ensembles. No training or GPU support.
Use CPython 3.12 on Linux x86-64 with glibc 2.34+ or Apple silicon with macOS 15+.

```python
import numpy as np
from xgblood import load_model

plan = load_model("model.ubj")
scores = plan.predict(np.load("test.npy"))  # 2D float32 in training column order
```

Serving needs only NumPy. Install `xgblood[verify]` to compare with XGBoost
3.5.0 using `xgblood bench model.ubj --data test.npy`. On macOS install
libomp for XGBoost. See [examples and limitations](https://github.com/context-dot-dev/xgblood#quickstart).
