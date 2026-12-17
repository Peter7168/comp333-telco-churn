import pandas as pd, glob, os
base='/home/claude/claude_side/stages'
pd.set_option('display.width',250); pd.set_option('display.max_columns',60)
files=sorted(glob.glob(base+'/ibm_*/*'))
dfs={}
for f in files:
    df=pd.read_excel(f) if f.endswith('xlsx') else pd.read_csv(f)
    dfs[os.path.basename(f)]=df
    print('=====',f.replace(base+'/',''),df.shape)
    info=pd.DataFrame({'dtype':df.dtypes.astype(str),'nulls':df.isna().sum(),'nunique':df.nunique(),
        'sample':[repr(df[c].dropna().iloc[0]) if df[c].notna().any() else None for c in df]})
    # blank strings
    info['blank']=[ (df[c].astype(str).str.strip()=='').sum() if df[c].dtype==object else 0 for c in df]
    print(info.to_string())
    print('dup rows',df.duplicated().sum())
    if f.endswith('xlsx'):
        import openpyxl; wb=openpyxl.load_workbook(f,read_only=True); print('sheets',wb.sheetnames)
