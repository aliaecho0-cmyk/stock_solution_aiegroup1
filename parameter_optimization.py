import glob
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import optuna


FOLDER_PATH = "/Users/zhouzirui/Desktop/set/*.csv"

RANDOM_SEED = 42
TRAIN_STOCKS = 70
TEST_STOCKS = 30
MAX_STOCKS = TRAIN_STOCKS + TEST_STOCKS

N_TRIALS_STAGE1 = 200
N_TRIALS_STAGE2_ADDITIONAL = 800

VOL_LOOKBACK_DAYS = 30
VOL_THRESHOLD = 0.05
PERCENTILE_WINDOW_DAYS = 120

MIN_TRADES = 5


def safe_score(acc, ret, dd, trades):
    if trades < 5:
        return -10.0
    if ret <= 0:
        return float(ret - dd)
    profit_ratio = float(ret / (dd + 1e-6)) if dd > 0 else float(ret * 10)
    score = 0.7 * profit_ratio + 0.3 * acc
    return float(np.clip(score, -10, 20))


@dataclass(frozen=True)
class SeriesData:
    name: str
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    sector_return: np.ndarray


def _clamp_num(x: float, lo: float, hi: float) -> float:
    if not np.isfinite(x):
        return lo
    return float(min(hi, max(lo, x)))


def _single_z(values: np.ndarray, window: int) -> float | None:
    if values.shape[0] < window:
        return None
    s = values[-window:]
    m = float(s.mean())
    d = float(np.sqrt(((s - m) ** 2).mean()))
    if d == 0:
        return 0.0
    return float((values[-1] - m) / d)


def _rolling_percentile(scores: List[float | None], window: int, p: float) -> List[float | None]:
    out: List[float | None] = [None] * len(scores)
    for i in range(len(scores)):
        start = max(0, i - window + 1)
        sub = scores[start : i + 1]
        valid = [v for v in sub if v is not None]
        if len(valid) < window:
            out[i] = None
            continue
        valid.sort()
        idx = int(math.floor(len(valid) * p))
        if idx >= len(valid):
            idx = len(valid) - 1
        out[i] = float(valid[idx])
    return out


def compute_signals(series: SeriesData, params: Dict[str, float | int]) -> np.ndarray:
    o = series.open
    h = series.high
    l = series.low
    c = series.close
    v = series.volume
    sret = series.sector_return
    n = c.shape[0]

    zw_choppy = int(params["zw_choppy"])
    zw_trend = int(params["zw_trend"])

    q_trend = float(params["q_trend"])
    q_money = float(params["q_money"])
    q_sector = float(params["q_sector"])
    q_vp = float(params["q_vp"])

    chase_ret5_max = float(params["chase_ret5_max"])
    take_profit_ret1 = float(params["take_profit_ret1"])
    stop_loss_ret1 = float(params["stop_loss_ret1"])

    raw_trend = np.zeros(n, dtype=np.float64)
    raw_money = np.zeros(n, dtype=np.float64)
    raw_sector = np.zeros(n, dtype=np.float64)
    raw_vp = np.zeros(n, dtype=np.float64)

    for i in range(n):
        prev = i - 1
        if prev < 0:
            continue

        ret5 = (c[prev] / c[prev - 5] - 1.0) if prev >= 5 else 0.0
        ma5 = float(c[prev - 4 : prev + 1].mean()) if prev >= 4 else float(c[prev])
        ma20 = float(c[prev - 19 : prev + 1].mean()) if prev >= 19 else float(c[prev])
        raw_trend[i] = 0.6 * ret5 + 0.4 * (ma5 - ma20) / (ma20 if ma20 != 0 else 1.0)

        vol_ma20 = float(v[prev - 19 : prev + 1].mean()) if prev >= 19 else float(v[prev])
        vol_ratio = float(v[prev] / (vol_ma20 if vol_ma20 != 0 else 1.0))
        amp = float((h[prev] - l[prev]) / (c[prev] if c[prev] != 0 else 1.0))
        raw_money[i] = 0.7 * vol_ratio + 0.3 * amp

        stock_ret1 = (c[prev] / c[prev - 1] - 1.0) if prev >= 1 else 0.0
        raw_sector[i] = 0.5 * float(sret[prev]) + 0.5 * (stock_ret1 - float(sret[prev]))

        ret1 = (c[prev] / c[prev - 1] - 1.0) if prev >= 1 else 0.0
        if prev >= 4:
            hi5 = float(np.max(h[prev - 4 : prev + 1]))
            lo5 = float(np.min(l[prev - 4 : prev + 1]))
            r5 = hi5 - lo5
            min_l5 = lo5
        else:
            r5 = float(h[prev] - l[prev])
            min_l5 = float(l[prev])
        pos5 = float((c[prev] - min_l5) / (r5 if r5 != 0 else 1.0))
        raw_vp[i] = 0.6 * (float(v[prev]) * ret1) + 0.4 * pos5

    scores_trend: List[float | None] = []
    scores_money: List[float | None] = []
    scores_sector: List[float | None] = []
    scores_vp: List[float | None] = []

    for i in range(n):
        vol30 = 0.0
        if i >= VOL_LOOKBACK_DAYS:
            j0 = i - VOL_LOOKBACK_DAYS
            sub = (h[j0:i] - l[j0:i]) / np.where(c[j0:i] == 0, 1.0, c[j0:i])
            vol30 = float(np.mean(sub))
        zw = zw_choppy if vol30 < VOL_THRESHOLD else zw_trend

        scores_trend.append(_single_z(raw_trend[: i + 1], zw))
        scores_money.append(_single_z(raw_money[: i + 1], zw))
        scores_sector.append(_single_z(raw_sector[: i + 1], zw))
        scores_vp.append(_single_z(raw_vp[: i + 1], zw))

    p_trend = _rolling_percentile(scores_trend, PERCENTILE_WINDOW_DAYS, q_trend)
    p_money = _rolling_percentile(scores_money, PERCENTILE_WINDOW_DAYS, q_money)
    p_sector = _rolling_percentile(scores_sector, PERCENTILE_WINDOW_DAYS, q_sector)
    p_vp = _rolling_percentile(scores_vp, PERCENTILE_WINDOW_DAYS, q_vp)

    final = np.zeros(n, dtype=np.int8)
    for i in range(n):
        prev = i - 1
        if prev < 0:
            continue

        sT = scores_trend[i]
        sM = scores_money[i]
        sS = scores_sector[i]
        sV = scores_vp[i]
        if (
            sT is None
            or sM is None
            or sS is None
            or sV is None
            or p_trend[i] is None
            or p_money[i] is None
            or p_sector[i] is None
            or p_vp[i] is None
        ):
            continue

        scT = 1 if sT > p_trend[i] else 0
        scM = 1 if sM > p_money[i] else 0
        scS = 1 if sS > p_sector[i] else 0
        scV = 1 if sV > p_vp[i] else 0

        total = scT + scM + scS + scV
        ret5prev = (c[prev] / c[prev - 5] - 1.0) if prev >= 5 else 0.0
        ret1prev = (c[prev] / c[prev - 1] - 1.0) if prev >= 1 else 0.0

        res = 0
        if scS == 1 and total >= 3 and ret5prev <= chase_ret5_max:
            res = 1
            if ret1prev >= take_profit_ret1 or ret1prev <= -stop_loss_ret1:
                res = 0
        final[i] = res

    return final


def eval_window(series: SeriesData, signals: np.ndarray, start: int, end: int) -> Tuple[float, float, float, int]:
    o = series.open
    c = series.close

    equity = 1.0
    peak = 1.0
    max_dd = 0.0

    pos = False
    entry = 0.0
    trades = 0

    sig_cnt = 0
    hits = 0

    for i in range(start, end):
        sig = int(signals[i])

        if sig == 1:
            sig_cnt += 1
            if c[i] > o[i]:
                hits += 1

        if sig == 1 and not pos:
            pos = True
            entry = float(o[i])
            trades += 1
        elif sig == 0 and pos:
            equity *= float(o[i]) / (entry if entry != 0 else 1.0)
            pos = False
            entry = 0.0

        eq_close = equity * (float(c[i]) / (entry if entry != 0 else 1.0)) if pos else equity
        if eq_close > peak:
            peak = eq_close
        dd = (peak - eq_close) / peak if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    equity_final = equity * (float(c[end - 1]) / (entry if entry != 0 else 1.0)) if pos else equity
    ret_pct = (equity_final - 1.0) * 100.0
    dd_pct = max_dd * 100.0
    acc_pct = (hits / sig_cnt * 100.0) if sig_cnt > 0 else 0.0
    return acc_pct, ret_pct, dd_pct, trades


def make_folds(n: int, zw_max: int) -> List[Tuple[int, int]]:
    warmup = PERCENTILE_WINDOW_DAYS + VOL_LOOKBACK_DAYS + zw_max + 10
    if warmup >= n - 10:
        return []
    step = 63
    win = 63
    folds = []
    i = warmup
    while i + win <= n:
        folds.append((i, i + win))
        i += step
    return folds


def load_all_series(paths: List[str]) -> List[SeriesData]:
    out: List[SeriesData] = []
    for p in paths:
        df = pd.read_csv(p)
        need = ["Date", "Open", "High", "Low", "Close", "Volume", "Sector_Return"]
        for col in need:
            if col not in df.columns:
                raise ValueError(f"Missing column {col} in {p}")

        df = df.copy()
        dt = pd.to_datetime(df["Date"], errors="coerce")
        df["__ts"] = dt.astype("int64", errors="ignore")
        df = df[df["__ts"].notna()]
        df = df.sort_values("__ts")

        for col in ["Open", "High", "Low", "Close", "Volume", "Sector_Return"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=["Open", "High", "Low", "Close", "Volume"])
        df["Sector_Return"] = df["Sector_Return"].fillna(0.0)

        def arr(col: str) -> np.ndarray:
            return df[col].to_numpy(dtype=np.float64)

        name = os.path.basename(p)
        out.append(
            SeriesData(
                name=name,
                open=arr("Open"),
                high=arr("High"),
                low=arr("Low"),
                close=arr("Close"),
                volume=arr("Volume"),
                sector_return=arr("Sector_Return"),
            )
        )
    return out


def evaluate_dataset(series_list: List[SeriesData], params: Dict[str, float | int]) -> Dict[str, float]:
    zw_max = max(int(params["zw_choppy"]), int(params["zw_trend"]))

    per_stock_scores = []
    per_stock_acc = []
    per_stock_ret = []
    per_stock_dd = []
    per_stock_trades = []

    for s in series_list:
        folds = make_folds(len(s.close), zw_max)
        if not folds:
            continue
        sig = compute_signals(s, params)
        fold_scores = []
        fold_acc = []
        fold_ret = []
        fold_dd = []
        fold_tr = []
        for a, b in folds:
            acc, ret, dd, tr = eval_window(s, sig, a, b)
            fold_scores.append(safe_score(acc, ret, dd, tr))
            fold_acc.append(acc)
            fold_ret.append(ret)
            fold_dd.append(dd)
            fold_tr.append(tr)

        if fold_scores:
            per_stock_scores.append(float(np.mean(fold_scores)))
            per_stock_acc.append(float(np.mean(fold_acc)))
            per_stock_ret.append(float(np.mean(fold_ret)))
            per_stock_dd.append(float(np.mean(fold_dd)))
            per_stock_trades.append(float(np.mean(fold_tr)))

    if not per_stock_scores:
        return {
            "score_mean": -10.0,
            "acc_mean": 0.0,
            "ret_mean": 0.0,
            "dd_mean": 0.0,
            "trades_mean": 0.0,
            "stocks_used": 0.0,
        }

    return {
        "score_mean": float(np.mean(per_stock_scores)),
        "acc_mean": float(np.mean(per_stock_acc)),
        "ret_mean": float(np.mean(per_stock_ret)),
        "dd_mean": float(np.mean(per_stock_dd)),
        "trades_mean": float(np.mean(per_stock_trades)),
        "stocks_used": float(len(per_stock_scores)),
    }


def suggest_params(trial: optuna.Trial) -> Dict[str, float | int]:
    zw_choppy = trial.suggest_int("zw_choppy", 20, 120)
    zw_trend = trial.suggest_int("zw_trend", 30, 220)

    q_trend = trial.suggest_float("q_trend", 0.55, 0.95, step=0.01)
    q_money = trial.suggest_float("q_money", 0.55, 0.95, step=0.01)
    q_sector = trial.suggest_float("q_sector", 0.55, 0.95, step=0.01)
    q_vp = trial.suggest_float("q_vp", 0.55, 0.95, step=0.01)

    chase_ret5_max = trial.suggest_float("chase_ret5_max", 0.05, 0.35, step=0.005)
    take_profit_ret1 = trial.suggest_float("take_profit_ret1", 0.02, 0.12, step=0.005)
    stop_loss_ret1 = trial.suggest_float("stop_loss_ret1", 0.01, 0.12, step=0.005)

    return {
        "zw_choppy": int(zw_choppy),
        "zw_trend": int(zw_trend),
        "q_trend": float(_clamp_num(q_trend, 0.01, 0.99)),
        "q_money": float(_clamp_num(q_money, 0.01, 0.99)),
        "q_sector": float(_clamp_num(q_sector, 0.01, 0.99)),
        "q_vp": float(_clamp_num(q_vp, 0.01, 0.99)),
        "chase_ret5_max": float(_clamp_num(chase_ret5_max, 0.0, 2.0)),
        "take_profit_ret1": float(_clamp_num(take_profit_ret1, 0.0, 2.0)),
        "stop_loss_ret1": float(_clamp_num(stop_loss_ret1, 0.0, 2.0)),
    }


def make_objective(train_series: List[SeriesData]):
    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial)
        zw_max = max(int(params["zw_choppy"]), int(params["zw_trend"]))

        scores = []
        step_idx = 0

        for s in train_series:
            folds = make_folds(len(s.close), zw_max)
            if not folds:
                continue

            sig = compute_signals(s, params)
            fold_scores = []
            for (a, b) in folds:
                acc, ret, dd, trades = eval_window(s, sig, a, b)
                fold_scores.append(safe_score(acc, ret, dd, trades))

            if not fold_scores:
                continue

            stock_score = float(np.mean(fold_scores))
            scores.append(stock_score)

            step_idx += 1
            trial.report(float(np.mean(scores)), step=step_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if not scores:
            return -10.0
        return float(np.mean(scores))

    return objective


def to_ui_params(best: Dict[str, float | int]) -> Dict[str, float | int]:
    return {
        "normalization_choppyWindowDays": int(best["zw_choppy"]),
        "normalization_trendWindowDays": int(best["zw_trend"]),
        "percentile_trend": int(round(float(best["q_trend"]) * 100)),
        "percentile_money": int(round(float(best["q_money"]) * 100)),
        "percentile_sector": int(round(float(best["q_sector"]) * 100)),
        "percentile_vp": int(round(float(best["q_vp"]) * 100)),
        "filter_chaseRet5Max_pct": float(round(float(best["chase_ret5_max"]) * 100, 2)),
        "filter_takeProfitRet1_pct": float(round(float(best["take_profit_ret1"]) * 100, 2)),
        "filter_stopLossRet1_pct": float(round(float(best["stop_loss_ret1"]) * 100, 2)),
    }


def main():
    paths = sorted(glob.glob(FOLDER_PATH))
    if len(paths) < MAX_STOCKS:
        raise RuntimeError(f"Need at least {MAX_STOCKS} CSV files, found {len(paths)} at {FOLDER_PATH}")

    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(paths)
    paths = paths[:MAX_STOCKS]

    train_paths = paths[:TRAIN_STOCKS]
    test_paths = paths[TRAIN_STOCKS:TRAIN_STOCKS + TEST_STOCKS]

    train_series = load_all_series(train_paths)
    test_series = load_all_series(test_paths)

    objective = make_objective(train_series)

    sampler1 = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study1 = optuna.create_study(direction="maximize", sampler=sampler1)
    study1.optimize(objective, n_trials=N_TRIALS_STAGE1, show_progress_bar=True)

    top_trials = [t for t in study1.trials if t.value is not None]
    top_trials.sort(key=lambda t: t.value, reverse=True)
    warm_trials = top_trials[:10]

    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=50,
        n_warmup_steps=10,
        interval_steps=1,
    )
    sampler2 = optuna.samplers.TPESampler(seed=RANDOM_SEED)
    study2 = optuna.create_study(direction="maximize", sampler=sampler2, pruner=pruner)

    for t in warm_trials:
        study2.enqueue_trial(t.params)

    study2.optimize(objective, n_trials=N_TRIALS_STAGE2_ADDITIONAL, show_progress_bar=True)

    best_params = dict(study2.best_params)

    train_eval = evaluate_dataset(train_series, best_params)
    test_eval = evaluate_dataset(test_series, best_params)

    print("\n=== Best Params (UI units) ===")
    print(json.dumps(to_ui_params(best_params), ensure_ascii=False, indent=2))

    print("\n=== Walk-forward Train (70 stocks) ===")
    print(json.dumps(train_eval, ensure_ascii=False, indent=2))

    print("\n=== Walk-forward Test (30 stocks) ===")
    print(json.dumps(test_eval, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
