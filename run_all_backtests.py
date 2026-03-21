#!/usr/bin/env python3
"""전체 기간 v2.0 vs v3.0 백테스트 비교 스크립트"""
import subprocess, re, sys

PYTHON = "/opt/homebrew/bin/python3.13"
SCREENER = "/Users/byunghokim/Documents/주식/screener.py"
PERIODS = [20, 40, 60, 80, 100, 120, 140, 160, 180]

def run_backtest(days, enhance=True):
    cmd = [PYTHON, SCREENER, "--market", "ALL", "--top", "10", "--backtest", str(days)]
    if not enhance:
        cmd.append("--no-enhance")
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    output = result.stdout + result.stderr
    
    # Parse average returns from the summary line containing "평균"
    # Format: | 평균 | ... | +X.X% | +Y.Y% | +Z.Z% |
    for line in output.split('\n'):
        if '평균' in line:
            pcts = re.findall(r'[+-]?\d+\.\d+%', line)
            if len(pcts) >= 3:
                vals = [float(p.replace('%','')) for p in pcts[-3:]]
                return vals[0], vals[1], vals[2]
    
    # Fallback: try to find any summary
    print(f"  [WARN] Could not parse period={days}, enhance={enhance}")
    print(f"  Last 20 lines of output:")
    for l in output.strip().split('\n')[-20:]:
        print(f"    {l}")
    return None, None, None

results = {}
for period in PERIODS:
    print(f"\n{'='*60}")
    print(f"Period: {period}일전")
    print(f"{'='*60}")
    
    print(f"  Running v3.0 (enhance)...")
    v3 = run_backtest(period, enhance=True)
    print(f"  v3.0: 5d={v3[0]}%, 10d={v3[1]}%, 20d={v3[2]}%")
    
    print(f"  Running v2.0 (no-enhance)...")
    v2 = run_backtest(period, enhance=False)
    print(f"  v2.0: 5d={v2[0]}%, 10d={v2[1]}%, 20d={v2[2]}%")
    
    results[period] = {"v3": v3, "v2": v2}

# Print comparison table
print(f"\n\n{'='*80}")
print(f"{'v2.0 vs v3.0 전체 기간 백테스트 비교':^80}")
print(f"{'='*80}")
print(f"{'기간':>6} | {'v2.0 5d':>8} {'10d':>8} {'20d':>8} | {'v3.0 5d':>8} {'10d':>8} {'20d':>8} | {'Δ20d':>6}")
print(f"{'-'*6}-+-{'-'*26}-+-{'-'*26}-+-{'-'*6}")

v2_wins = 0
v3_wins = 0
for period in PERIODS:
    v2 = results[period]["v2"]
    v3 = results[period]["v3"]
    if v2[2] is not None and v3[2] is not None:
        delta = v3[2] - v2[2]
        if delta > 0:
            v3_wins += 1
        elif delta < 0:
            v2_wins += 1
        print(f"{period:>4}일 | {v2[0]:>+7.1f}% {v2[1]:>+7.1f}% {v2[2]:>+7.1f}% | {v3[0]:>+7.1f}% {v3[1]:>+7.1f}% {v3[2]:>+7.1f}% | {delta:>+5.1f}%")
    else:
        print(f"{period:>4}일 | {'N/A':>8} {'N/A':>8} {'N/A':>8} | {'N/A':>8} {'N/A':>8} {'N/A':>8} | {'N/A':>6}")

print(f"\nv3.0 우세: {v3_wins}/{len(PERIODS)} 기간, v2.0 우세: {v2_wins}/{len(PERIODS)} 기간")

# Check completion criteria
print(f"\n{'='*60}")
print(f"완료 조건 검증")
print(f"{'='*60}")

r80 = results.get(80)
r20 = results.get(20)
r180 = results.get(180)

criteria_met = True

if r80 and r80["v3"][2] is not None and r80["v2"][2] is not None:
    improved_80 = r80["v3"][2] > r80["v2"][2]
    print(f"1. 80일 20d수익률 개선: v2={r80['v2'][2]:+.1f}% → v3={r80['v3'][2]:+.1f}% {'✅' if improved_80 else '❌'}")
    if not improved_80: criteria_met = False
    
if r20 and r20["v3"][2] is not None and r20["v2"][2] is not None:
    improved_20 = r20["v3"][2] > r20["v2"][2]
    print(f"2. 20일 20d수익률 개선: v2={r20['v2'][2]:+.1f}% → v3={r20['v3'][2]:+.1f}% {'✅' if improved_20 else '❌'}")
    if not improved_20: criteria_met = False

if r180 and r180["v3"][2] is not None and r180["v2"][2] is not None:
    maintained_180 = r180["v3"][2] >= r180["v2"][2] - 2.0  # 2%p margin
    print(f"3. 180일 20d수익률 유지: v2={r180['v2'][2]:+.1f}% → v3={r180['v3'][2]:+.1f}% {'✅' if maintained_180 else '❌'}")
    if not maintained_180: criteria_met = False

print(f"\n{'🎉 모든 완료 조건 충족!' if criteria_met else '⚠️ 일부 조건 미충족'}")
