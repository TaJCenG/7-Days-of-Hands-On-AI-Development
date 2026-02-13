import pandas as pd
import numpy as np

np.random.seed(42)

n = 500

data = pd.DataFrame({
    "WordFreq_Free": np.random.rand(n),
    "WordFreq_Win": np.random.rand(n),
    "WordFreq_Money": np.random.rand(n),
    "CharFreq_Exclaim": np.random.rand(n)
})

# Create spam label based on rule (simulate real pattern)
data["Spam"] = (
    (data["WordFreq_Free"] +
     data["WordFreq_Win"] +
     data["WordFreq_Money"] +
     data["CharFreq_Exclaim"]) > 2
).astype(int)

data.to_csv("spam1_data.csv", index=False)

print("spam_data.csv created successfully!")
