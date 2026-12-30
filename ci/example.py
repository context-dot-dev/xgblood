import numpy as np
import xgboost as xgb

x = np.random.default_rng(42).standard_normal((8192, 8), dtype=np.float32)
train, rows = x[:4096], x[4096:]
data = xgb.DMatrix(train, label=train[:, 0] > train[:, 1], nthread=1)
model = xgb.train({"objective": "binary:logistic", "nthread": 1}, data, 32)
model.save_model("model.json")
np.save("test.npy", rows)
