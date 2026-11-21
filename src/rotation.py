"""旋轉計數（v0.4 前置模組）：估算空翻的翻轉圈數（側拍、矢狀面）。

原理：
1. 取「髖中心 → 肩中心」向量當身體長軸，用 atan2 算出每幀的帶號朝向角
2. 對有效幀做 np.unwrap，把 -180°/+180° 的跳變接起來，得到累積旋轉角
3. 在騰空段（髖部明顯高於平時的區間）內，取累積角的淨變化 = 翻轉角度
4. 翻轉角度 / 360 = 圈數，並四捨五入到最接近的半圈（空翻多以半圈為單位描述）

限制（誠實聲明）：
- 只量「空翻」（繞左右軸的翻轉）。「轉體」（繞身體長軸）在 2D 單鏡頭看不到，量不了
- 正規化座標的 x/y 比例不同，請用 --width/--height 給原始解析度，否則角度會被壓扁
- 騰空段若有大段關鍵點丟失（> max_gap 幀），unwrap 可能少算一圈，會在 notes 警告

用法:
    python src/rotation.py 影片_analysis/keypoints_clean.csv --width 1920 --height 1080
    python src/rotation.py keypoints_clean.csv --start 1.2 --end 2.4   # 手動指定騰空區間（秒）
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class RotationResult:
    found: bool
    rotation_deg: float = np.nan     # 騰空段淨翻轉角度（帶號：正 = 畫面上順時針）
    turns: float = np.nan            # 圈數（絕對值）
    turns_rounded: float = np.nan    # 四捨五入到 0.5 圈
    direction: str = ""              # "逆時針" / "順時針"（畫面方向；前空翻或後空翻取決於選手面向）
    start_time_s: float = np.nan
    end_time_s: float = np.nan
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        if not self.found:
            return "旋轉計數：" + "; ".join(self.notes or ["無法判定"])
        lines = [
            f"旋轉計數：{self.turns:.2f} 圈（約 {self.turns_rounded:g} 圈，{self.direction}）",
            f"  區間 {self.start_time_s:.2f}s – {self.end_time_s:.2f}s，淨翻轉 {self.rotation_deg:+.0f}°",
        ]
        lines += [f"  ⚠ {n}" for n in self.notes]
        return "\n".join(lines)


def body_orientation(df: pd.DataFrame, aspect: float = 16 / 9) -> np.ndarray:
    """每幀身體長軸朝向角（度，-180~180）。0° = 直立（頭朝上），y 向下的影像座標。

    aspect = 影片寬 / 高，用來把正規化座標還原成等比例。
    """
    sh_x = (df["left_shoulder_x"] + df["right_shoulder_x"]) / 2
    sh_y = (df["left_shoulder_y"] + df["right_shoulder_y"]) / 2
    hip_x = (df["left_hip_x"] + df["right_hip_x"]) / 2
    hip_y = (df["left_hip_y"] + df["right_hip_y"]) / 2
    vx = (sh_x - hip_x).to_numpy() * aspect
    vy = (sh_y - hip_y).to_numpy()
    # 直立時 vy < 0；取 atan2(vx, -vy) 讓直立 = 0°，往畫面右倒 = 正
    return np.degrees(np.arctan2(vx, -vy))


def _flight_window(df: pd.DataFrame, fps: float) -> tuple[int, int] | None:
    """用髖部高度找最長的騰空段，回傳 (起, 迄) 的 index；前後各多留 0.1 秒。"""
    hip_h = 1.0 - (df["left_hip_y"] + df["right_hip_y"]) / 2
    h = hip_h.to_numpy()
    valid = ~np.isnan(h)
    if valid.sum() < fps:
        return None
    med, top = np.nanmedian(h), np.nanmax(h)
    if top - med < 0.05:  # 髖部沒有明顯升高 → 沒有騰空
        return None
    airborne = valid & (h > med + 0.4 * (top - med))

    best, cur_start = (0, -1), None
    for i, a in enumerate(np.append(airborne, False)):
        if a and cur_start is None:
            cur_start = i
        elif not a and cur_start is not None:
            if i - cur_start > best[1] - best[0]:
                best = (cur_start, i)
            cur_start = None
    if best[1] - best[0] < max(3, int(0.15 * fps)):
        return None
    # 往兩側延伸到髖部回到接近平時高度（起跳／落地瞬間也在翻），再多留 0.1 秒
    near_ground = med + 0.1 * (top - med)
    lo, hi = best[0], best[1] - 1
    while lo > 0 and (np.isnan(h[lo - 1]) or h[lo - 1] > near_ground):
        lo -= 1
    while hi < len(h) - 1 and (np.isnan(h[hi + 1]) or h[hi + 1] > near_ground):
        hi += 1
    pad = int(0.1 * fps)
    return max(0, lo - pad), min(len(df) - 1, hi + pad)


def count_rotation(
    df: pd.DataFrame,
    fps: float | None = None,
    aspect: float = 16 / 9,
    start_s: float | None = None,
    end_s: float | None = None,
    max_gap: int = 4,
) -> RotationResult:
    """估算騰空段的翻轉圈數。df 為 keypoints_clean.csv（需有 time_s 與肩/髖座標）。"""
    if fps is None:
        dt = np.nanmedian(np.diff(df["time_s"].to_numpy()))
        fps = 1.0 / dt if dt and dt > 0 else 30.0

    if start_s is not None or end_s is not None:
        t = df["time_s"].to_numpy()
        lo = 0 if start_s is None else int(np.searchsorted(t, start_s))
        hi = len(df) - 1 if end_s is None else int(np.searchsorted(t, end_s, side="right")) - 1
        window = (lo, hi) if hi > lo else None
    else:
        window = _flight_window(df, fps)
    if window is None:
        return RotationResult(found=False, notes=["找不到騰空段（可用 --start/--end 手動指定）"])

    lo, hi = window
    seg = df.iloc[lo : hi + 1].reset_index(drop=True)
    ori = body_orientation(seg, aspect)
    ok = ~np.isnan(ori)
    if ok.sum() < 3:
        return RotationResult(found=False, notes=["騰空段內有效關鍵點太少"])

    notes = []
    idx = np.flatnonzero(ok)
    gaps = np.diff(idx) - 1
    if gaps.size and gaps.max() > max_gap:
        notes.append(f"騰空段有 {gaps.max()} 幀連續丟失，圈數可能少算")

    unwrapped = np.unwrap(np.radians(ori[ok]))
    total = float(np.degrees(unwrapped[-1] - unwrapped[0]))
    turns = abs(total) / 360.0

    # 相鄰有效幀轉超過 150° 代表 unwrap 很可能猜錯方向
    step = np.abs(np.degrees(np.diff(unwrapped)))
    if step.size and step.max() > 150:
        notes.append("相鄰幀旋轉過大（幀率太低或關鍵點跳動），結果僅供參考")
    if turns < 0.25:
        notes.append("翻轉不到 1/4 圈，可能不是空翻動作")

    t = seg["time_s"].to_numpy()
    return RotationResult(
        found=True,
        rotation_deg=total,
        turns=turns,
        turns_rounded=round(turns * 2) / 2,
        direction="—" if turns < 0.25 else ("順時針" if total > 0 else "逆時針"),
        start_time_s=float(t[idx[0]]),
        end_time_s=float(t[idx[-1]]),
        notes=notes,
    )


def main():
    p = argparse.ArgumentParser(description="空翻圈數估算（讀 keypoints_clean.csv）")
    p.add_argument("csv", type=Path, help="pipeline 輸出的 keypoints_clean.csv")
    p.add_argument("--width", type=int, default=1920, help="原始影片寬（像素）")
    p.add_argument("--height", type=int, default=1080, help="原始影片高（像素）")
    p.add_argument("--start", type=float, help="騰空起點（秒），不填則自動偵測")
    p.add_argument("--end", type=float, help="騰空終點（秒），不填則自動偵測")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    res = count_rotation(df, aspect=args.width / args.height, start_s=args.start, end_s=args.end)
    print(res.summary())


if __name__ == "__main__":
    main()
