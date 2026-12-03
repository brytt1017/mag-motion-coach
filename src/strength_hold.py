"""器械模組 v0.5（第一步）：吊環／鞍馬靜止力量動作的角度判定。

讀 pipeline 輸出的 keypoints_clean.csv，自動找出「靜止支撐段」，
量測身體線條相對目標姿勢的角度偏差，並對應 FIG MAG 靜止動作的參考扣分級距。

支援動作（--skill）：
    planche       水平支撐（側拍）：身體線（肩→踝）應水平，手臂伸直
    front_lever   前水平（側拍）：同上，懸垂姿勢
    back_lever    後水平（側拍）：同上
    l_sit         L 型支撐（側拍）：腿（髖→踝）應水平，軀幹直立
    cross         十字支撐（正拍）：雙臂（肩→腕）應與肩同高、水平
    support       直臂支撐（側拍）：身體線應鉛直

原理：
1. 每幀取肩、肘、腕、髖、膝、踝的移動速度（正規化座標 / 秒），取中位數當「動作量」
2. 動作量低於 still_thresh 的最長連續區間 = 靜止段；FIG 要求靜止 2 秒
3. 在靜止段內取「目標線條」與水平（或鉛直）的夾角中位數 = 角度偏差
4. 偏差對應級距：≤15° → −0.10、≤30° → −0.30、≤45° → −0.50、>45° → 可能不予認定
   靜止不足 2 秒另外標註（實際認定與扣分由裁判判斷）

⚠ 誠實聲明
    這不是評分系統，也不能取代裁判。單鏡頭 2D 量測有透視誤差，
    鏡頭沒有正對動作平面時，角度會被低估或高估。
    門檻值放在 THRESHOLDS，請用自己的影片校準。

用法:
    python src/strength_hold.py 影片_analysis/keypoints_clean.csv --skill planche
    python src/strength_hold.py keypoints_clean.csv --skill cross --width 1080 --height 1920
    python src/strength_hold.py keypoints_clean.csv --skill l_sit --start 3.0 --end 6.0
"""

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# FIG MAG 一般錯誤扣分級距
SMALL, MEDIUM, LARGE = 0.10, 0.30, 0.50

THRESHOLDS = {
    "still_thresh": 0.06,   # 動作量門檻（正規化座標/秒），低於此視為靜止
    "min_hold_s": 2.0,      # FIG 靜止動作需維持 2 秒
    "min_segment_s": 0.5,   # 短於此的靜止段不列入
    "dev_small": 15.0,      # 角度偏差（度）
    "dev_medium": 30.0,
    "dev_large": 45.0,
    "elbow_bent": 165.0,    # 手肘角小於此 → 屈臂
    "pike": 160.0,          # 水平類動作髖角小於此 → 屈髖
}

SIDES = ("left", "right")
JOINTS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")

# 動作 -> (量測線段起點, 終點, 目標方向, 說明, 拍攝角度)
SKILLS = {
    "planche": ("shoulder", "ankle", "horizontal", "水平支撐", "側拍"),
    "front_lever": ("shoulder", "ankle", "horizontal", "前水平", "側拍"),
    "back_lever": ("shoulder", "ankle", "horizontal", "後水平", "側拍"),
    "l_sit": ("hip", "ankle", "horizontal", "L 型支撐", "側拍"),
    "cross": ("shoulder", "wrist", "horizontal", "十字支撐", "正拍"),
    "support": ("shoulder", "ankle", "vertical", "直臂支撐", "側拍"),
}


@dataclass
class HoldResult:
    found: bool
    skill: str = ""
    start_time_s: float = np.nan
    end_time_s: float = np.nan
    hold_s: float = np.nan
    deviation_deg: float = np.nan     # 目標線條偏離水平／鉛直的角度（中位數）
    elbow_min_deg: float = np.nan     # 靜止段內雙肘角中位數的較小者
    hip_angle_deg: float = np.nan     # 肩-髖-踝夾角（180 = 身體打直）
    deduction: float = 0.0
    items: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def summary(self) -> str:
        name = SKILLS.get(self.skill, ("", "", "", self.skill))[3]
        if not self.found:
            return f"{name} 靜止判定：" + "; ".join(self.notes or ["無法判定"])
        lines = [
            f"{name} 靜止判定：{self.start_time_s:.2f}s – {self.end_time_s:.2f}s（維持 {self.hold_s:.2f}s）",
            f"  角度偏差 {self.deviation_deg:.1f}°｜肘角 {self.elbow_min_deg:.0f}°｜髖角 {self.hip_angle_deg:.0f}°",
        ]
        if self.items:
            lines.append(f"  估算扣分 −{self.deduction:.2f}（僅供參考）")
            lines += [f"    · {cat} −{val:.2f}：{why}" for cat, val, why in self.items]
        else:
            lines.append("  未偵測到明顯角度扣分項（不代表零扣分）")
        lines += [f"  ⚠ {n}" for n in self.notes]
        return "\n".join(lines)


def _mid(df: pd.DataFrame, joint: str, axis: str) -> np.ndarray:
    return ((df[f"left_{joint}_{axis}"] + df[f"right_{joint}_{axis}"]) / 2).to_numpy()


def _line_angle(x0, y0, x1, y1, aspect: float, target: str) -> np.ndarray:
    """線段與水平（或鉛直）的夾角，0~90 度。"""
    dx = np.abs(x1 - x0) * aspect
    dy = np.abs(y1 - y0)
    ang = np.degrees(np.arctan2(dy, dx))  # 0 = 水平
    return ang if target == "horizontal" else 90.0 - ang


def _joint_angle(df, a, b, c, side, aspect) -> np.ndarray:
    ax, ay = df[f"{side}_{a}_x"].to_numpy() * aspect, df[f"{side}_{a}_y"].to_numpy()
    bx, by = df[f"{side}_{b}_x"].to_numpy() * aspect, df[f"{side}_{b}_y"].to_numpy()
    cx, cy = df[f"{side}_{c}_x"].to_numpy() * aspect, df[f"{side}_{c}_y"].to_numpy()
    v1x, v1y, v2x, v2y = ax - bx, ay - by, cx - bx, cy - by
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = (v1x * v2x + v1y * v2y) / (np.hypot(v1x, v1y) * np.hypot(v2x, v2y))
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def motion_energy(df: pd.DataFrame, fps: float, aspect: float = 16 / 9) -> np.ndarray:
    """每幀動作量：各關節速度（正規化座標/秒）的中位數。"""
    speeds = []
    for side in SIDES:
        for j in JOINTS:
            x = df[f"{side}_{j}_x"].to_numpy() * aspect
            y = df[f"{side}_{j}_y"].to_numpy()
            v = np.hypot(np.gradient(x), np.gradient(y)) * fps
            speeds.append(v)
    with np.errstate(all="ignore"):
        e = np.nanmedian(np.vstack(speeds), axis=0)
    # 0.2 秒移動平均，壓掉關鍵點抖動
    k = max(1, int(0.2 * fps))
    return pd.Series(e).rolling(k, center=True, min_periods=1).median().to_numpy()


def _hold_window(energy: np.ndarray, fps: float, thresh: float) -> tuple[int, int] | None:
    still = np.nan_to_num(energy, nan=np.inf) < thresh
    best, cur = (0, -1), None
    for i, s in enumerate(np.append(still, False)):
        if s and cur is None:
            cur = i
        elif not s and cur is not None:
            if i - cur > best[1] - best[0] + 1:
                best = (cur, i - 1)
            cur = None
    if best[1] - best[0] + 1 < THRESHOLDS["min_segment_s"] * fps:
        return None
    return best


def _grade(dev: float) -> tuple[float, str] | None:
    if dev <= 5:
        return None
    if dev <= THRESHOLDS["dev_small"]:
        return SMALL, f"偏差 {dev:.0f}°（≤{THRESHOLDS['dev_small']:.0f}°）"
    if dev <= THRESHOLDS["dev_medium"]:
        return MEDIUM, f"偏差 {dev:.0f}°（{THRESHOLDS['dev_small']:.0f}°–{THRESHOLDS['dev_medium']:.0f}°）"
    return LARGE, f"偏差 {dev:.0f}°（>{THRESHOLDS['dev_medium']:.0f}°）"


def judge_hold(
    df: pd.DataFrame,
    skill: str,
    fps: float | None = None,
    aspect: float = 16 / 9,
    start_s: float | None = None,
    end_s: float | None = None,
) -> HoldResult:
    """判定靜止力量動作。df 為 keypoints_clean.csv。"""
    if skill not in SKILLS:
        raise ValueError(f"未知動作 {skill}，可用：{', '.join(SKILLS)}")
    a, b, target, _, view = SKILLS[skill]
    t = df["time_s"].to_numpy()
    if fps is None:
        dt = np.nanmedian(np.diff(t))
        fps = 1.0 / dt if dt and dt > 0 else 30.0

    if start_s is not None or end_s is not None:
        lo = 0 if start_s is None else int(np.searchsorted(t, start_s))
        hi = len(df) - 1 if end_s is None else int(np.searchsorted(t, end_s, side="right")) - 1
        window = (lo, hi) if hi > lo else None
    else:
        window = _hold_window(motion_energy(df, fps, aspect), fps, THRESHOLDS["still_thresh"])
    if window is None:
        return HoldResult(found=False, skill=skill, notes=["找不到靜止段（可用 --start/--end 手動指定）"])

    lo, hi = window
    seg = df.iloc[lo : hi + 1].reset_index(drop=True)
    dev_series = _line_angle(_mid(seg, a, "x"), _mid(seg, a, "y"),
                             _mid(seg, b, "x"), _mid(seg, b, "y"), aspect, target)
    if np.isnan(dev_series).mean() > 0.5:
        return HoldResult(found=False, skill=skill, notes=["靜止段內有效關鍵點太少"])

    dev = float(np.nanmedian(dev_series))
    elbow = float(min(np.nanmedian(_joint_angle(seg, "shoulder", "elbow", "wrist", s, aspect)) for s in SIDES))
    hip = float(np.nanmedian(np.nanmean(
        [_joint_angle(seg, "shoulder", "hip", "ankle", s, aspect) for s in SIDES], axis=0)))
    hold_s = float(t[hi] - t[lo])

    res = HoldResult(found=True, skill=skill, start_time_s=float(t[lo]), end_time_s=float(t[hi]),
                     hold_s=hold_s, deviation_deg=dev, elbow_min_deg=elbow, hip_angle_deg=hip)

    g = _grade(dev)
    if g:
        res.items.append(("姿勢角度", g[0], g[1]))
    if elbow < THRESHOLDS["elbow_bent"]:
        res.items.append(("屈臂", SMALL if elbow > 145 else MEDIUM, f"肘角 {elbow:.0f}°"))
    if skill in ("planche", "front_lever", "back_lever", "support") and hip < THRESHOLDS["pike"]:
        res.items.append(("屈髖", SMALL if hip > 145 else MEDIUM, f"髖角 {hip:.0f}°"))
    res.deduction = round(sum(v for _, v, _ in res.items), 2)

    if dev > THRESHOLDS["dev_large"]:
        res.notes.append(f"偏差超過 {THRESHOLDS['dev_large']:.0f}°，此動作可能不予認定")
    if hold_s < THRESHOLDS["min_hold_s"]:
        res.notes.append(f"靜止僅 {hold_s:.2f}s，未達 {THRESHOLDS['min_hold_s']:.0f} 秒")
    res.notes.append(f"此動作建議{view}；鏡頭未正對動作平面時角度會失真")
    return res


def main():
    p = argparse.ArgumentParser(description="吊環／鞍馬靜止力量動作角度判定（讀 keypoints_clean.csv）")
    p.add_argument("csv", type=Path, help="pipeline 輸出的 keypoints_clean.csv")
    p.add_argument("--skill", required=True, choices=list(SKILLS), help="動作種類")
    p.add_argument("--width", type=int, default=1920, help="原始影片寬（像素）")
    p.add_argument("--height", type=int, default=1080, help="原始影片高（像素）")
    p.add_argument("--start", type=float, help="靜止起點（秒），不填則自動偵測")
    p.add_argument("--end", type=float, help="靜止終點（秒），不填則自動偵測")
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    res = judge_hold(df, args.skill, aspect=args.width / args.height, start_s=args.start, end_s=args.end)
    print(res.summary())


if __name__ == "__main__":
    main()
