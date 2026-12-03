import pandas as pd
import numpy as np

RANDOM_SEED = 42  # 固定 seed，任何隨機步驟都要用它，確保可重現
np.random.seed(RANDOM_SEED)

df = pd.read_csv("credit-dirty.csv")

# 讀取資料：全部先當文字讀取，才能保留 late、n/a、?? 等原始值
df = pd.read_csv("credit-dirty.csv", dtype=str, keep_default_na=False)
rows_before = len(df)
print("處理前總列數：", rows_before)

# 1. ID:空白不能補也不能自己編號(之後要依 ID 對還款紀錄)→整列排除,並印出清單
blank_id = df["ID"].str.strip() == ""
excluded_blank = df[blank_id]
df = df[~blank_id]
print("ID 空白、排除：", len(excluded_blank), "列")


# 2. ID 重複:完全相同的整列是同一批資料匯出兩次→保留第一筆,其餘隔離
dup = df.duplicated(keep="first")
quarantined_dup = df[dup]
df = df[~dup]
print("整列重複、隔離：", len(quarantined_dup), "列")
assert df["ID"].is_unique, "還有 ID 重複但內容不同的列，要回去問客戶"

# 排除清單印出來,抄進 transformation_report.md(資料夾裡只能有一個.csv,所以不另存成 csv)
print("ID 空白的列（原始檔的第幾列，不含標題列）：", [i + 1 for i in excluded_blank.index])
print("被隔離的重複 ID：", sorted(quarantined_dup["ID"].astype(int).tolist()))


# 3. AGE :- 1(舊系統未填)、unknown(字跡無法辨識)、空白(漏填)都不是真的年齡→設 NULL
df["AGE"]= pd.to_numeric(df["AGE"].replace({"-1":"","unknown":""}),errors="coerce").astype("Int64")


# 4. MARITAL_STATUS :?? 與 NULL 是申請人拒答→設 NULL;欄位保留但之後不得當模型特徵（法遵）
df["MARITAL_STATUS"] = df["MARITAL_STATUS"].replace({" ?? ": "","NULL": ""})


# 5. PAY_0 :- 2、-1、0 都是正常代碼,保留;late 只知道有逾期、不知道幾個月 →設 NULL,不猜月數
df["PAY_0"] = pd.to_numeric(df["PAY_0"].replace({"late":""}),errors="coerce").astype("Int64")

# 6. BILL_AMT1:空白=還沒出帳(新戶,金額真的是e)→補e;n/a=同步失敗、金額未知 →設 NULL
df["BILL_AMT1"]=df["BILL_AMT1"].replace({"": "0", "n/a":""})
df["BILL_AMT1"]=pd.to_numeric(df["BILL_AMT1"],errors="coerce").astype("Int64")

# 7. signup_at:三個系統三種格式,統一成 ISO-8601 UTC;not-a-date 無法復原→設 NULL

def to_utc(value):
    v = value.strip()
    if v == "" or v == "not-a-date":
        return ""
    if "/" in v and len(v) == 10:  #舊系統 MM/DD/YYYY，只有日期，台北時間當天 00:00
        t = pd.to_datetime(v, format="%m/%d/%Y").tz_localize("Asia/Taipei")
    elif "+08:00" in v:  # 分行臨櫃，台北時間
        t = pd.to_datetime(v, format="%Y/%m/%d %H:%M%z")
    else:  # 網路申請，已經是 UTC
        t = pd.to_datetime(v)
    return t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")

df["signup_at"] = df["signup_at"].apply(to_utc)

# 8. default、LEAK_FUTURE_DEFAULT:檢查過,只有:和1,不處理
# LEAK_FUTURE_DEFAULT 是結果期之後才回填的,保留在資料裡,但之後不得當模型特徵
print("處理後總列數:",len(df))
key =["ID", "PAY_0", "default"]
missing = df[key].replace("",np.nan).isna().any(axis=1).mean()
print("missing_rate(ID、PAY_0、default 任一欄缺值的列數÷總列數):",round(missing, 4))
for col in df.columns:
  print(f" {col}空值比例:",round(df[col].replace("",np.nan).isna().mean(), 4))

df.to_csv("credit-clean.csv", index=False)
