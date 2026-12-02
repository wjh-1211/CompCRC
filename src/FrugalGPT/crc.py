import math


class CRCEval:
    def __init__(self, threshold, alpha, n, accepted, errors_among_accepted, r_hat, r_crc, coverage, unnecessary_rate=0.0):
        self.threshold = threshold
        self.alpha = alpha
        self.n = n
        self.accepted = accepted
        self.errors_among_accepted = errors_among_accepted
        self.r_hat = r_hat
        self.r_crc = r_crc
        self.coverage = coverage
        self.unnecessary_rate = unnecessary_rate


# ===== Bounded-loss CRC (continuous losses in [0,1]) =====
class CRCLossEval:
    def __init__(
        self,
        threshold,
        alpha,
        n,
        accepted,
        mean_loss_hat,
        loss_upper,
        coverage,
    ):
        self.threshold = float(threshold)
        self.alpha = float(alpha)
        self.n = int(n)
        self.accepted = int(accepted)
        self.mean_loss_hat = float(mean_loss_hat)
        self.loss_upper = float(loss_upper)
        self.coverage = float(coverage)


def _hoeffding_upper_bound(mean_hat: float, m: int, alpha: float) -> float:
    """One-sided Hoeffding upper bound for bounded losses in [0,1].

    With probability >= 1-alpha (over calibration sample),
        E[loss | accepted] <= mean_hat + sqrt(log(1/alpha)/(2m))

    NOTE: This is a generic bounded-loss concentration bound.
    It is different from the original CRC 0-1 risk bound used above.
    """
    if m <= 0:
        return 1.0
    a = float(alpha)
    a = min(max(a, 1e-12), 1.0 - 1e-12)
    rad = (math.log(1.0 / a) / (2.0 * float(m))) ** 0.5
    return float(min(1.0, max(0.0, float(mean_hat) + float(rad))))


def evaluate_crc_loss(confidences, losses, threshold, alpha):
    """Evaluate CRC-style safety for continuous bounded loss in [0,1].

    losses[i] should be in [0,1], e.g. loss = 1 - token_f1.
    We compute mean loss among accepted samples and a Hoeffding upper bound.
    """
    if len(confidences) != len(losses):
        raise ValueError("confidences and losses must have same length")

    n = len(confidences)
    accepted_idx = [i for i, s in enumerate(confidences) if float(s) >= float(threshold)]
    m = len(accepted_idx)
    if m == 0:
        mean_hat = 0.0
        upper = 1.0
        cov = 0.0
        return CRCLossEval(threshold, alpha, n, 0, mean_hat, upper, cov)

    total = 0.0
    for i in accepted_idx:
        li = float(losses[i])
        # be defensive about bounds
        if li < 0.0:
            li = 0.0
        elif li > 1.0:
            li = 1.0
        total += li
    mean_hat = total / float(m)
    upper = _hoeffding_upper_bound(mean_hat, m, alpha)
    cov = float(m) / float(n) if n > 0 else 0.0
    return CRCLossEval(threshold, alpha, n, m, mean_hat, upper, cov)


def find_crc_safe_threshold_loss(confidences, losses, alpha, prefer="max_coverage", grid=None):
    """Find a safe confidence threshold for bounded loss using a Hoeffding upper bound.

    A threshold is considered safe if `loss_upper <= alpha`.
    """
    if len(confidences) != len(losses):
        raise ValueError("confidences and losses must have same length")
    if len(confidences) == 0:
        raise ValueError("empty calibration set")
    alpha = float(alpha)

    if grid is None:
        uniq = sorted(set(float(s) for s in confidences))
        grid = [0.0] + uniq + [1.0]

    all_evals = []
    for t in grid:
        ev = evaluate_crc_loss(confidences, losses, float(t), alpha)
        all_evals.append(ev)

    safe = [ev for ev in all_evals if ev.loss_upper <= alpha]
    if not safe:
        return None, all_evals

    if prefer == "max_coverage":
        safe.sort(key=lambda e: (e.coverage, e.threshold), reverse=True)
    elif prefer == "min_threshold":
        safe.sort(key=lambda e: e.threshold)
    elif prefer == "max_threshold":
        safe.sort(key=lambda e: e.threshold, reverse=True)
    else:
        # keep behavior simple for this new path
        raise ValueError("prefer must be one of: max_coverage|min_threshold|max_threshold")

    return safe[0], all_evals


def crc_risk_bound(n, r_hat):
    """
    CRC 0-1 风险上界（与你给的公式一致）：
        R_CRC = (n/(n+1)) * R_hat + (1/(n+1))
    其中 n 是流入该层/子问题的校准样本数，R_hat 使用相同流入数 n 作为分母。
    """
    if n <= 0:
        raise ValueError("n must be positive")
    return (n / (n + 1.0)) * float(r_hat) + (1.0 / (n + 1.0))


def evaluate_crc(confidences, is_error, threshold, alpha):
    """
    给定阈值 threshold，计算：
    - accepted: 置信度 >= threshold 的样本数
    - errors_among_accepted: 采信样本中错误数
    - r_hat: 以流入样本数 n 为分母的经验错误率
    - r_crc: CRC 风险上界
    - coverage: accepted / n
    """
    if len(confidences) != len(is_error):
        raise ValueError("confidences and is_error must have same length")

    n = len(confidences)
    accepted_idx = [i for i, s in enumerate(confidences) if float(s) >= float(threshold)]
    accepted = len(accepted_idx)

    if accepted == 0:
        # 没有任何样本被采信：经验风险按 0 处理（coverage=0）
        r_hat = 0.0
        r_crc = crc_risk_bound(n, r_hat)
        
        # 计算 Unnecessary Rate (Rejected but Correct)
        # 因为全部拒绝，所以所有正确的样本都被浪费了
        unnecessary_count = sum(1 for i in range(n) if int(is_error[i]) == 0)
        unnecessary_rate = unnecessary_count / n if n > 0 else 0.0
        
        return CRCEval(
            float(threshold),
            float(alpha),
            n,
            0,
            0,
            r_hat,
            r_crc,
            0.0,
            unnecessary_rate
        )

    errors = 0
    for i in accepted_idx:
        errors += 1 if int(is_error[i]) == 1 else 0

    r_hat = errors / n if n > 0 else 0.0
    r_crc = crc_risk_bound(n, r_hat)
    
    # 计算 Unnecessary Rate (Rejected but Correct)
    rejected_idx = [i for i, s in enumerate(confidences) if float(s) < float(threshold)]
    unnecessary_count = sum(1 for i in rejected_idx if int(is_error[i]) == 0)
    unnecessary_rate = unnecessary_count / n if n > 0 else 0.0
    
    return CRCEval(
        float(threshold),
        float(alpha),
        n,
        accepted,
        errors,
        float(r_hat),
        float(r_crc),
        float(accepted / n),
        unnecessary_rate
    )


def find_crc_safe_threshold(confidences, is_error, alpha, prefer="max_coverage", grid=None):
    """
    在候选阈值集合上搜索 CRC-safe 的 threshold。

    返回:
      (best_eval_or_None, all_evals)

    prefer:
      - "max_coverage": 在 r_crc <= alpha 的阈值中选 coverage 最大（通常阈值更低）
      - "min_threshold": 选 threshold 最小（更激进）
      - "max_threshold": 选 threshold 最大（更保守）
      - "balanced": 综合考虑 Coverage 和 Unnecessary Rate (Score = Coverage - 0.5 * Unnecessary)
      - "cost_sensitive": 在安全阈值中优先最小化 unnecessary rate，再最大化 coverage
    """
    if len(confidences) != len(is_error):
        raise ValueError("confidences and is_error must have same length")
    if len(confidences) == 0:
        raise ValueError("empty calibration set")
    alpha = float(alpha)

    if grid is None:
        # 用所有 unique confidence 作为候选阈值 + 边界 0/1
        uniq = sorted(set(float(s) for s in confidences))
        grid = [0.0] + uniq + [1.0]

    all_evals = []
    for t in grid:
        ev = evaluate_crc(confidences, is_error, float(t), alpha)
        all_evals.append(ev)

    safe = []
    for ev in all_evals:
        if ev.r_crc <= alpha:
            safe.append(ev)
    if not safe:
        return None, all_evals

    if prefer == "max_coverage":
        # coverage 大优先；并列时阈值更高优先一点（更保守）
        safe.sort(key=lambda e: (e.coverage, e.threshold), reverse=True)
    elif prefer == "min_threshold":
        safe.sort(key=lambda e: e.threshold)
    elif prefer == "max_threshold":
        safe.sort(key=lambda e: e.threshold, reverse=True)
    elif prefer == "balanced":
        # 动态平衡策略：乌托邦点距离最小化 (Utopia Point Distance Minimization)
        # 理想情况：Coverage = 1.0, UnnecessaryRate = 0.0
        # 我们寻找离这个理想点 (1, 0) 欧几里得距离最近的阈值。
        # 这种方法不需要预设 gamma 或 lambda，能自动适应数据的 trade-off 曲线形状。
        #X轴：Unnecessary Rate (越低越好，理想是 0),y轴：Coverage (越高越好，理想是 1)

        def distance_to_utopia(e):
            # D = sqrt((1 - Coverage)^2 + (Unnecessary - 0)^2)
            # 我们希望 D 越小越好 
            return ((1.0 - e.coverage) ** 2 + (e.unnecessary_rate) ** 2) ** 0.5
        
        # 按距离从小到大排序（越小越接近完美）
        safe.sort(key=distance_to_utopia)
    elif prefer == "cost_sensitive":
        safe.sort(key=lambda e: (e.unnecessary_rate, -e.coverage, e.r_crc, e.threshold))
    else:
        raise ValueError("prefer must be one of: max_coverage|min_threshold|max_threshold|balanced|cost_sensitive")

    return safe[0], all_evals


def route_crc_accept(raw_conf, crc_conf, route_threshold, crc_threshold):
    """Return whether one layer accepts under a route+CRC gate."""
    return float(raw_conf) >= float(route_threshold) and float(crc_conf) >= float(crc_threshold)


def route_crc_reach_masks(
    l1_raw,
    l2_raw,
    l3_raw,
    l1_crc,
    l2_crc,
    l3_crc,
    tau1,
    tau2,
    tau3,
    t1,
    t2,
    t3,
):
    """Build actual cascade reach masks for route+CRC.

    L2 is reached when L1 does not accept under route+CRC. L3 is reached when
    both L1 and L2 do not accept. The L3 route gate still controls whether L3
    can contribute a certified acceptance.
    """
    arrays = [l1_raw, l2_raw, l3_raw, l1_crc, l2_crc, l3_crc]
    n = min(len(xs) for xs in arrays) if arrays else 0
    reach1 = []
    reach2 = []
    reach3 = []

    for i in range(n):
        l1_accept = route_crc_accept(l1_raw[i], l1_crc[i], tau1, t1)
        l2_can_accept = (not l1_accept) and route_crc_accept(l2_raw[i], l2_crc[i], tau2, t2)

        reach1.append(float(l1_raw[i]) >= float(tau1))
        reach2.append((not l1_accept) and float(l2_raw[i]) >= float(tau2))
        reach3.append((not l1_accept) and (not l2_can_accept) and float(l3_raw[i]) >= float(tau3))

    return reach1, reach2, reach3

# 插入分析
def analyze_tradeoff(confs, errs, layer_name):
    """
    在校准阶段分析不同阈值下的 Risk (Missed Upgrade) vs Cost (Unnecessary Upgrade)
    """
    print(f"\n  [{layer_name} Calibration Trade-off Analysis]")
    print(f"  {'Threshold':<10} | {'Coverage':<10} | {'Empirical Risk':<15} | {'Unnecessary Rate':<20}")
    print(f"  {'-'*65}")
    
    # 选取一些典型的阈值点进行观察，包括一些高置信度区域
    thresholds = sorted(list(set([0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99] + [round(t, 4) for t in confs[:5]])))
    thresholds = sorted(list(set([t for t in thresholds if 0 <= t <= 1])))[-10:] # 只看最高的10个点

    for t in thresholds:
        # 模拟在该阈值下的决策
        accepted_indices = [i for i, c in enumerate(confs) if c >= t]
        rejected_indices = [i for i, c in enumerate(confs) if c < t]
        
        n_total = len(confs)
        if n_total == 0: continue

        n_accepted = len(accepted_indices)
        coverage = n_accepted / n_total
        
        # 1. Missed Upgrade 风险: 接受了，但是是错的
        # CRC 关注的是 Risk = Missed / Accepted
        n_missed = sum(1 for i in accepted_indices if errs[i] == 1)
        risk = n_missed / n_accepted if n_accepted > 0 else 0.0
        # 2. Unnecessary Upgrade 开销: 拒绝了，但其实是对的
        # 浪费的钱
        n_unnecessary = sum(1 for i in rejected_indices if errs[i] == 0)
        unnecessary_rate = n_unnecessary / n_total
        
        print(f"  {t:<10.4f} | {coverage:<10.2f} | {risk:<15.4f} | {unnecessary_rate:<20.4f}")
    print(f"  {'-'*65}\n")
