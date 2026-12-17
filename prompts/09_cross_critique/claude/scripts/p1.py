import pandas as pd, glob
B='/home/claude/claude_side/critique/'
for f in sorted(glob.glob(B+'ibm_github/*.csv')):
    d=pd.read_csv(f); print(f, d.shape); print(d.dtypes.to_string()); print(d.head(2).T.to_string()); print()
for f in sorted(glob.glob(B+'ibm_cognos/*.xlsx')):
    d=pd.read_excel(f); print(f, d.shape); print(d.dtypes.to_string()); print(d.head(2).T.to_string()); print()
