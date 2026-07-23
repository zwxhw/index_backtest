"""
数据采集模块 — 拉取沪深300、中证500、中证1000 日线收盘数据
"""
import pandas as pd

try:
    import akshare as ak
except ImportError:
    ak = None
from pathlib import Path
from datetime import datetime, timedelta

DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "index_daily.csv"

INDICES = {
    "沪深300": "000300",
    "中证500": "000905",
    "中证1000": "000852",
}


class IndexDataCollector:
    """指数数据采集器"""

    def __init__(self, csv_path: Path = DEFAULT_PATH):
        self.csv_path = csv_path
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

    # ── 内部 ──────────────────────────────────────────────

    def _fetch_one(self, code: str, name: str, start: str, end: str) -> pd.Series:
        df = ak.stock_zh_index_daily(symbol=f"sh{code}")
        df["date"] = pd.to_datetime(df["date"])
        mask = (df["date"] >= start) & (df["date"] <= end)
        s = df.loc[mask, ["date", "close"]].copy()
        s = s.rename(columns={"close": name}).set_index("date")[name]
        return s.round(4)

    def _load_existing(self) -> pd.DataFrame:
        if self.csv_path.exists():
            for enc in ["utf-8-sig", "utf-8", "gbk", "gb2312", "gb18030"]:
                try:
                    df = pd.read_csv(self.csv_path, index_col=0, parse_dates=True, encoding=enc)
                    df.index = pd.to_datetime(df.index)
                    return df
                except (UnicodeDecodeError, UnicodeError):
                    continue
            # Last resort
            df = pd.read_csv(self.csv_path, index_col=0, parse_dates=True, encoding="latin-1")
            df.index = pd.to_datetime(df.index)
            return df
        return pd.DataFrame()

    # ── 公开 ──────────────────────────────────────────────

    def fetch_all(self, start: str = "2015-01-01") -> pd.DataFrame:
        """全量拉取三只指数数据"""
        end = datetime.now().strftime("%Y-%m-%d")
        print(f"[collector] 全量拉取: {start} → {end}")

        series_list = []
        for name, code in INDICES.items():
            print(f"  {name} ({code})...", end=" ", flush=True)
            s = self._fetch_one(code, name, start, end)
            print(f"{len(s)} 条")
            series_list.append(s)

        df = pd.concat(series_list, axis=1).sort_index()
        df.index.name = "date"
        df.to_csv(self.csv_path, encoding="utf-8-sig", float_format="%.4f")
        print(f"[collector] 保存至 {self.csv_path}，共 {len(df)} 个交易日\n")
        return df

    def update(self, lookback_days: int = 10) -> pd.DataFrame:
        """增量更新：只拉最近 lookback_days 天，与已有数据合并去重"""
        existing = self._load_existing()
        last_date = existing.index.max() if not existing.empty else None

        start = (
            (last_date - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
            if last_date
            else "2015-01-01"
        )
        end = datetime.now().strftime("%Y-%m-%d")

        print(f"[collector] 增量更新: {start} → {end}")

        series_list = []
        for name, code in INDICES.items():
            print(f"  {name} ({code})...", end=" ", flush=True)
            s = self._fetch_one(code, name, start, end)
            print(f"{len(s)} 条")
            series_list.append(s)

        new_df = pd.concat(series_list, axis=1).sort_index()
        new_df.index.name = "date"

        if not existing.empty:
            # 合并：已有数据用新数据覆盖（闭市修复）
            combined = existing.combine_first(new_df)
            # 然后追加新日期
            new_only = new_df[~new_df.index.isin(existing.index)]
            df = pd.concat([existing, new_only]).sort_index()
            # 对重叠部分用最新数据更新
            for idx in new_df.index.intersection(existing.index):
                df.loc[idx] = new_df.loc[idx]
        else:
            df = new_df

        df.to_csv(self.csv_path, encoding="utf-8-sig", float_format="%.4f")
        print(f"[collector] 保存至 {self.csv_path}，共 {len(df)} 个交易日\n")
        return df

    def load(self) -> pd.DataFrame:
        """加载本地已有数据"""
        return self._load_existing()


def load_data(csv_path: Path = DEFAULT_PATH) -> pd.DataFrame:
    """便捷函数：加载本地数据"""
    return IndexDataCollector(csv_path).load()
