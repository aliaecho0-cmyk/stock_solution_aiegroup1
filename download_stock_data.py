import os
from datetime import datetime, timedelta
import akshare as ak
import pandas as pd

# ===== 0. 强制关闭代理（解决连接中断的关键）=====
os.environ["HTTP_PROXY"] = ""
os.environ["HTTPS_PROXY"] = ""
os.environ["ALL_PROXY"] = ""


def download_data():
    print("=" * 45)
    print("   A股数据下载器 (适配 WebApp)")
    print("=" * 45)

    stock_code = input("请输入A股代码（如 600519）：").strip()
    if not stock_code: return

    # 计算日期范围 (最近一年)
    end_date = datetime.today()
    start_date = end_date - timedelta(days=1095)
    start_date_str = start_date.strftime("%Y%m%d")
    end_date_str = end_date.strftime("%Y%m%d")

    try:
        print(f"\n正在尝试下载 {stock_code} 的行情数据...")

        # --- 策略 A: 使用 ak.stock_zh_a_hist (东方财富接口) ---
        try:
            df = ak.stock_zh_a_hist(
                symbol=stock_code,
                period="daily",
                start_date=start_date_str,
                end_date=end_date_str,
                adjust="qfq"
            )
        except Exception:
            df = pd.DataFrame()

        # --- 策略 B: 备用接口 (Sina 新浪接口) ---
        if df.empty:
            print("默认接口连接失败，正在尝试备用接口 (Sina)...")
            prefix = "sh" if stock_code.startswith('6') else "sz"
            df = ak.stock_zh_a_daily(symbol=prefix + stock_code, start_date=start_date_str, end_date=end_date_str)
            df = df.reset_index()
            df = df.rename(columns={'date': '日期', 'open': '开盘', 'high': '最高', 'low': '最低', 'close': '收盘',
                                    'volume': '成交量'})

        if df.empty:
            print("错误：无法连接到任何数据源，请检查网络或关闭 VPN。")
            return

        # 格式化基础列
        df = df[["日期", "开盘", "最高", "最低", "收盘", "成交量"]]
        df.columns = ["Date", "Open", "High", "Low", "Close", "Volume"]

        # --- 补全板块收益率 (WebApp 必需) ---
        print("\n正在获取基准指数数据...")
        print("1. 沪深300 (sh000300 - 推荐)")
        print("2. 上证指数 (sh000001)")
        print("3. 创业板指 (sz399006)")
        choice = input("请选择基准指数 (默认 1): ").strip()

        idx_symbol = "sh000300"
        if choice == "2":
            idx_symbol = "sh000001"
        elif choice == "3":
            idx_symbol = "sz399006"

        try:
            # 使用新浪财经的指数接口
            print(f"正在从新浪接口下载 {idx_symbol} 的基准数据...")
            idx = ak.stock_zh_index_daily(symbol=idx_symbol)
            if idx is not None and not idx.empty:
                idx = idx.sort_index()
                # 计算指数每日收益率
                idx['Sector_Return'] = idx['close'].pct_change().fillna(0)

                # 准备合并
                idx_to_merge = idx.reset_index()
                idx_to_merge['Date_fmt'] = pd.to_datetime(idx_to_merge['date']).dt.strftime('%Y-%m-%d')
                df['Date_fmt'] = pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d')

                # 左连接合并 (修复了列名冲突导致的 KeyError)
                df = pd.merge(df, idx_to_merge[['Date_fmt', 'Sector_Return']], on='Date_fmt', how='left')

                # 统一日期格式并删除临时列
                df['Date'] = df['Date_fmt']
                df = df.drop(columns=['Date_fmt'])
                print(f"√ 基准指数 {idx_symbol} 获取并合并成功！")
            else:
                print("× 接口未返回数据。")
        except Exception as e:
            print(f"× 基准指数获取失败: {e}")

        # 如果没有 Sector_Return 列（比如 merge 失败），则补全为 0
        if 'Sector_Return' not in df.columns:
            df['Sector_Return'] = 0

        # 数据清洗与格式化
        df['Sector_Return'] = df['Sector_Return'].ffill().fillna(0)
        for col in ['Open', 'High', 'Low', 'Close', 'Sector_Return']:
            df[col] = pd.to_numeric(df[col], errors='coerce').round(4)

        # 确保成交量为整数
        df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(0).astype(int)

        # ===== 固定保存路径到 /Users/zhouzirui/Documents/trae_projects/trea_project_5 =====
        output_dir = "/Users/zhouzirui/Documents/trae_projects/trea_project_5"
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, f"{stock_code}_data.csv")

        df.to_csv(output_file, index=False, encoding="utf-8-sig")

        print("\n" + "√" * 20)
        print(f"下载成功！")
        print(f"文件已保存至: {output_file}")
        print(f"数据条数: {len(df)}")
        print("√" * 20)
        print(f"\n请在 WebApp 中上传此文件开始分析。")
    except Exception as e:
        print(f"\n发生未知错误: {e}")


if __name__ == "__main__":
    download_data()