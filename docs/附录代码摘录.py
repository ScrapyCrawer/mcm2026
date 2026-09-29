# -*- coding: utf-8 -*-
"""
论文附录代码摘录（供直接复制进 Word 附录）

每段前的注释块给出：编写语言 / 程序作用 / 程序来源。
复制时若不需要注释形式的说明，可删去每段前的 # 号，改排为正文段落。
"""


#==============================================================================
# 附录 3  问题一：候选架次枚举与 0-1 集合划分整数规划
#
# 【编写语言】Python 3（依赖 numpy、scipy.optimize.milp）
#
# 【程序作用】针对单个服务区，枚举所有满足载质量、装载体积与返航能量余量约束的
#             候选架次（含机型选择与货箱组合）；再以 0-1 集合划分模型求解"每个
#             货箱恰好被一个架次覆盖"的组批方案，并按下层目标分层求解，实现架次数—
#             总能耗—累计作业时间的字典序择优。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             GitHub Copilot（模型 ChatGPT 5.6 Luna）
#==============================================================================

def _candidate_sorties(boxes, uav_types, geom, delta):
    """枚举一个服务区内满足质量、体积和能量约束的候选架次。"""
    candidates = []
    for uav_type, uav in uav_types.items():
        safe_payload = max_safe_payload(uav, geom, delta=delta)
        mass_limit = min(uav["payload_max"], safe_payload)

        for size in range(1, len(boxes) + 1):
            for subset in combinations(boxes, size):
                mass = sum(box["mass"] for box in subset)
                volume = sum(box["volume"] for box in subset)
                if mass > mass_limit + 1e-9 or volume > uav["volume_max"] + 1e-12:
                    continue

                energy, flight_time = roundtrip_energy_time(uav, geom, mass)
                reserve = uav["soc_min"] if delta is None else delta
                if energy > uav["e_batt"] * (1.0 - reserve) + 1e-9:
                    continue

                ground_time = (
                    uav["t_prep"]
                    + uav["t_load_box"] * size
                    + uav["t_handover_base"]
                    + uav["t_handover_box"] * size
                )
                candidates.append({
                    "service_id": boxes[0]["service_id"],
                    "uav_type": uav_type,
                    "boxes": [box["box_id"] for box in subset],
                    "mass": mass,
                    "volume": volume,
                    "time_s": ground_time + flight_time,
                    "energy_kwh": energy,
                    "soc_back": sortie_soc(uav, energy),
                })
    return candidates


def _solve_layer(candidates, box_ids, objective, fixed=None):
    """求解一层 0-1 集合划分模型。"""
    box_index = {box_id: i for i, box_id in enumerate(box_ids)}
    matrix = np.zeros((len(box_ids), len(candidates)))
    for col, candidate in enumerate(candidates):
        for box_id in candidate["boxes"]:
            matrix[box_index[box_id], col] = 1.0

    constraints = [LinearConstraint(csc_matrix(matrix), 1.0, 1.0)]
    if fixed:
        for values, upper in fixed:
            constraints.append(
                LinearConstraint(csc_matrix(values.reshape(1, -1)), -np.inf, upper)
            )

    result = milp(
        c=np.asarray(objective, dtype=float),
        integrality=np.ones(len(candidates)),
        bounds=Bounds(0.0, 1.0),
        constraints=constraints,
        options={"time_limit": 120.0},
    )
    if not result.success or result.x is None:
        raise RuntimeError(f"整数规划求解失败: {result.message}")
    selected = [i for i, value in enumerate(result.x) if value > 0.5]
    return selected, float(result.fun), result


#==============================================================================
# 附录 4  问题二：实体无人机与共享电池的列表调度解码器
#
# 【编写语言】Python 3
#
# 【程序作用】把上层搜索给出的"架次列表"解码为可执行的资源时间安排：按最迟开始
#             时刻（Least-Slack-First）逐架次排序，为每个架次分配最早可用的同型
#             无人机与共享电池，计算准备、装载、飞行与交接时间，交付后更新电池
#             SOC 并安排两阶段充电，同时记录硬时限违约与能量不可行项。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             Claude Code（模型 DeepSeek V4 Flash）
#==============================================================================

def decode_schedule(
    plans: list[dict[str, Any]],
    data: dict[str, Any],
    start_time: float = 0.0,
    earliest_start: dict[int, float] | None = None,
) -> dict[str, Any]:
    """用 Least-Slack-First 解码架次，并分配无人机与共享电池。

    ``earliest_start`` 按 plan 下标给出该架次的最早开始时刻，用于问题三的「运输滞后」：
    中继来不及到位时，把对应运输架次整体推迟后重试。默认 None，行为与原实现逐位一致。
    """
    vehicles = deepcopy(data["resources"]["vehicles"])
    batteries = _initial_batteries(data["resources"])
    vehicle_states = {
        vehicle["id"]: {
            "id": vehicle["id"],
            "uav_type": vehicle["uav_type"],
            "available_at": start_time,
            "used": False,
        }
        for vehicle in vehicles
    }
    decoded = []
    infeasibilities = []
    pending = [
        (index, plan)
        for index, plan in enumerate(plans)
        if any(plan.get("deliveries", {}).values())
    ]

    def calculate_latest_start(plan: dict[str, Any]) -> float:
        try:
            preview = evaluate_sortie(
                route=plan["route"],
                deliveries=plan["deliveries"],
                uav_type=plan["uav_type"],
                uav_types=data["uav_types"],
            )
        except (KeyError, ValueError):
            return float("inf")
        slacks = [
            deadline - row["delivery_time_s"]
            for row in preview["deliveries"]
            for deadline in (row["t_first"], row["t_expect"])
            if deadline is not None
        ]
        return min(slacks, default=float("inf"))

    latest_starts = {
        index: calculate_latest_start(plan)
        for index, plan in pending
    }

    while pending:
        ranked = []
        for position, (index, plan) in enumerate(pending):
            uav_type = plan["uav_type"]
            vehicles = [
                vehicle for vehicle in vehicle_states.values()
                if vehicle["uav_type"] == uav_type
            ]
            batteries_for_type = batteries.get(uav_type, [])
            if not vehicles or not batteries_for_type:
                ranked.append((float("inf"), float("inf"), position, None, None))
                continue
            vehicle = min(vehicles, key=lambda item: item["available_at"])
            battery = min(batteries_for_type, key=lambda item: item.available_at)
            ranked.append((
                latest_starts[index],
                max(vehicle["available_at"], battery.available_at),
                position,
                vehicle,
                battery,
            ))

        _, _, position, vehicle, battery = min(ranked, key=lambda item: item[:3])
        plan_index, plan = pending.pop(position)
        uav_type = plan["uav_type"]
        if vehicle is None or battery is None:
            infeasibilities.append(f"架次 {len(decoded) + 1}: {uav_type} 资源库存不足")
            continue

        sortie_start = max(vehicle["available_at"], battery.available_at)
        if earliest_start:
            sortie_start = max(sortie_start, earliest_start.get(plan_index, 0.0))
        try:
            evaluation = evaluate_sortie(
                route=plan["route"],
                deliveries=plan["deliveries"],
                uav_type=uav_type,
                start_time=sortie_start,
                uav_types=data["uav_types"],
            )
        except (KeyError, ValueError) as error:
            infeasibilities.append(f"架次 {len(decoded) + 1}: {error}")
            continue

        if not evaluation["feasible_energy"]:
            infeasibilities.append(f"架次 {len(decoded) + 1}: 返航能量不足")
        if evaluation["first_deadline_violations"]:
            infeasibilities.append(
                f"架次 {len(decoded) + 1}: 首批货箱超时 {evaluation['first_deadline_violations']}"
            )
        if evaluation["medical_deadline_violations"]:
            infeasibilities.append(
                f"架次 {len(decoded) + 1}: 医疗物资超时 {evaluation['medical_deadline_violations']}"
            )

        end_time = evaluation["end_time_s"]
        battery.finish_sortie(end_time, evaluation["return_soc"])
        charge_time = battery.charge_to_full(
            data["resources"]["batteries"][uav_type]["full_charge_time_s"]
        )
        vehicle["available_at"] = end_time
        vehicle["used"] = True
        decoded.append({
            "sortie_id": f"Q2-{len(decoded) + 1:03d}",
            "plan_index": plan_index,
            "vehicle_id": vehicle["id"],
            "battery_id": battery.resource_id,
            "swap_time_s": SWAP_TIME_S,
            "charge_time_s": charge_time,
            "evaluation": evaluation,
        })

    all_deliveries = [
        delivery
        for sortie in decoded
        for delivery in sortie["evaluation"]["deliveries"]
    ]
    return {
        "sorties": decoded,
        "deliveries": all_deliveries,
        "infeasibilities": infeasibilities,
        "feasible": not infeasibilities,
        "makespan_s": max(
            (sortie["evaluation"]["end_time_s"] for sortie in decoded),
            default=start_time,
        ),
    }


#==============================================================================
# 附录 5  问题二：自适应大邻域搜索（ALNS）迭代主循环
#
# 【编写语言】Python 3
#
# 【程序作用】每次迭代以自适应权重抽取一类破坏算子与修复算子生成邻域解，按模拟退火
#             准则接受（ΔF ≤ 0 必接受，否则以 exp(-ΔF/T) 概率接受），并按"新最优 5 分 /
#             改进解 3 分 / 普通接受解 1 分"更新算子权重，温度按 0.995 逐代下降。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             Claude Code（模型 DeepSeek V4 Flash）
#==============================================================================

# （以下为 run() 函数内迭代主循环的循环体，已去除外层缩进）

for iteration in range(iterations):
    candidate, operator = _destroy_repair(
        copy.deepcopy(current), data, rng, operator_weights,
        current_eval["decoded"],
    )
    candidate_eval = _evaluate_solution(candidate, data)
    change = _search_score(candidate_eval) - _search_score(current_eval)
    accepted = change <= 0 or rng.random() < math.exp(-change / max(temperature, 1e-9))
    if (
        candidate_eval["decoded"]["feasible"]
        and candidate_eval["sorties"] < current_eval["sorties"]
    ):
        accepted = True
    if accepted:
        accepted_count += 1
        current = candidate_eval.get("plans", _strip_empty_plans(candidate))
        current_eval = candidate_eval
    new_best = candidate_eval["objective"] < best_eval["objective"]
    if new_best:
        best = copy.deepcopy(candidate_eval.get("plans", _strip_empty_plans(candidate)))
        best_eval = candidate_eval
    operator_name = next(
        name for name in operator_weights if operator.startswith(name)
    )
    reward = 5.0 if new_best else 0.0
    if accepted and change < 0.0:
        reward = max(reward, 3.0)
    elif accepted:
        reward = max(reward, 1.0)
    operator_scores[operator_name] += reward
    operator_counts[operator_name] += 1
    if (iteration + 1) % update_interval == 0:
        for name in operator_weights:
            if operator_counts[name] == 0:
                continue
            average_score = operator_scores[name] / operator_counts[name]
            operator_weights[name] = max(
                0.05,
                0.5 * operator_weights[name] + 0.5 * average_score,
            )
        operator_scores = {name: 0.0 for name in operator_weights}
        operator_counts = {name: 0 for name in operator_weights}
    log_rows.append({
        "iteration": iteration,
        "current_objective": current_eval["objective"],
        "best_objective": best_eval["objective"],
        "current_timeliness_s": current_eval["timeliness_s"],
        "current_makespan_s": current_eval["makespan_s"],
        "current_energy_kwh": current_eval["energy_kwh"],
        "current_sorties": current_eval["sorties"],
        "best_timeliness_s": best_eval["timeliness_s"],
        "best_makespan_s": best_eval["makespan_s"],
        "best_energy_kwh": best_eval["energy_kwh"],
        "best_sorties": best_eval["sorties"],
        "operator": operator,
        "accepted": accepted,
        "feasible": not candidate_eval["decoded"]["infeasibilities"],
        "temperature": temperature,
        "weight_" + operator_name: operator_weights[operator_name],
    })
    temperature *= 0.995


#==============================================================================
# 附录 6  问题三：通信链路预算与地形遮挡判定
#
# 【编写语言】Python 3（依赖 numpy）
#
# 【程序作用】按赛题附录 3 计算三类链路（运输机—网关、运输机—中继、中继—网关）的
#             双向最大允许传播损耗；并沿两端点视线连线以 15 m 步长采样 30 m DEM，
#             求沿线最小净空以判定是否被地形遮挡（端点所在像元按规则排除）。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             Claude Code（模型 DeepSeek V4 Flash）
#==============================================================================

# （以下两段取自同一文件，中间省略若干辅助函数）

def link_budget(link: dict[str, Any]) -> dict[str, float]:
    """按附录 3（1）计算三类链路的双向门限 L_max（dB）。

    方向 a→b 的最大允许损耗为 Pt_a + Gt_a + Gr_b - L_sys - P_th_b，
    双向链路取两个方向中较小者。同一端点的收发增益按配套数据取同一组值。
    """
    endpoints = link["endpoints"]
    p_th = link["p_sens"] + link["fade_margin"]

    def one_way(src: dict[str, float], dst: dict[str, float]) -> float:
        return src["pt_db"] + src["g_dbi"] + dst["g_dbi"] - link["l_sys"] - p_th

    def bidirectional(a: dict[str, float], b: dict[str, float]) -> float:
        return min(one_way(a, b), one_way(b, a))

    return {
        "transport_gateway": bidirectional(endpoints["transport"], endpoints["gateway"]),
        "transport_relay": bidirectional(endpoints["transport"], endpoints["relay_in"]),
        "relay_gateway": bidirectional(endpoints["relay_out"], endpoints["gateway"]),
        "threshold_dbm": p_th,
    }




def los_blocked(a: tuple[float, float, float], b: tuple[float, float, float],
                step_m: float = LOS_STEP_M) -> bool:
    """视线是否被地形遮挡。

    **与 ``path_loss_many`` 共用同一个采样器**（``_sample_lines``），这是刻意的：
    直连判定与中继判定若各用一套采样，会在擦边情形给出相反结论（实测约 0.13% 的
    样本双向翻转，净空仅 ±5 m 量级），同一条流水线里出现这种自相矛盾是无法辩护的。
    """
    targets = np.asarray([b], dtype=float)
    for _, blocked in _sample_lines(a, targets, step_m, group_size=1, chunk=96):
        return bool(blocked[0])
    return False




#==============================================================================
# 附录 7  问题三：中继无人机会话的能耗核算与在站服务调度
#
# 【编写语言】Python 3
#
# 【程序作用】核算一次中继会话的飞行、悬停与通信附加能耗并给出返航 SOC；在站服务
#             时按"先到先服务"确定建链与服务时段，不足则延后，同时保证同一中继机
#             相邻架次之间留有周转时间。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             Claude Code（模型 DeepSeek V4 Flash）
#==============================================================================

# （以下两段为 RelayState 类的成员方法，已去除类内缩进）

def session_energy(self, sess: dict[str, Any], t_leave: float,
                   comm_s: float | None = None) -> float:
    """某会话延长到 ``t_leave`` 时的总能耗：飞行 + 悬停 + 通信附加。

    ``comm_s`` 缺省按各需求窗口的**并集**计——通信附加功率是一个物理功率，同一时刻
    只可能付出一次；窗口重叠时逐个相加会凭空多算能耗。
    """
    e_go, e_back = self.energy_leg[sess["site_id"]]
    hover_s = t_leave - sess["arrive"]
    if comm_s is None:
        comm_s = (self.relay["t_link"]
                  + sum(b - a for a, b in _merge_spans(sess["busy"])))
    return e_go + e_back + hover_energy(self.relay, hover_s, comm_s)



def serve(self, site: dict[str, Any], a_start: float, a_end: float,
          plan_index: int, ref: str = "", commit: bool = True) -> tuple[bool, float]:
    """让该站在 ``[a_start, a_end]`` 有中继在站，返回**需要的运输推迟量**。

    **返回 (是否排上, 所需推迟量)**——这两个信息必须分开，不能把"排上了但要推迟
    300 s"和"完全排不上"混为一谈：先前只用"推迟量 > 0"判断未排上，导致大量
    **已经排上、只是需要推迟**的需求被误记成通信中断，中断量被严重高估。

    **只做一次试探、一次落子**：把"这一轮需要推迟多少"如实报给上层，由上层整体
    重解码后再来一轮（材料：规定的重试轮数只是计算停止条件）。

    先前在函数内部做了多轮"挪窗口重试"，那是个陷阱：试探不落子，状态不更新，
    于是它一边把窗口往后挪、一边对着仍然繁忙的旧状态算推迟，越挪越远——实测在
    任务刚开始、两架机都空闲的时刻就能算出 9232 s 的推迟量，推迟量在函数内部
    滚成雪球。跨轮次的重试必须由上层带着**重新解码后的状态**来做。

    单次尝试仍保持原子：先用 ``commit=False`` 把整个窗口的每一段都试探一遍，
    全部能排上才统一落子，否则挪窗口时会重复占用机位。

    需求若超出单架次续航，会按续航切成多段、由后续架次接力。
    """
    delay = self._serve_window(site, a_start, a_end, plan_index, ref,
                               commit=False)
    if delay <= 1e-9:
        if commit:
            self._serve_window(site, a_start, a_end, plan_index, ref, commit=True)
        return True, 0.0
    return False, delay



#==============================================================================
# 附录 8  问题四：原子执行单元、最少资源配置与任务分区全枚举
#
# 【编写语言】Python 3（依赖 pandas、numpy）
#
# 【程序作用】以并查集对"同一运输架次的服务区"求传递闭包，得到不可拆的原子执行单元；
#             用区间图着色（最大同时占用数）求各组各类资源的最少配置，并以贪心泳道
#             分配给出具体资源编号；最后用受限增长串枚举 K=2/K=3 的全部合法分区。
#
# 【程序来源】参赛队自行编写，在人工智能工具辅助下完成：
#             Claude Code（模型 DeepSeek V4 Flash）
#==============================================================================

# （以下两段取自同一文件，中间省略资源需求核算与择优等函数）

def atomic_units(sorties: pd.DataFrame) -> list[list[str]]:
    """按题目的显式耦合规则求不可拆单元：同一运输架次的服务区必须同组。

    对"服务区相连"关系取传递闭包（并查集）。只检查单个架次会漏掉传递关系——
    架次 p1 访问甲、乙，架次 p2 访问乙、丙，则甲乙丙必须同组。
    """
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for _, row in sorties.iterrows():
        seq = [s.strip() for s in str(row["服务区访问顺序"]).split("->")
               if s.strip().startswith("S")]
        for site in seq:
            find(site)                    # 单服务区架次也要注册进并查集
        for other in seq[1:]:
            union(seq[0], other)

    groups: dict[str, list[str]] = defaultdict(list)
    for site_id in sorted(parent):
        groups[find(site_id)].append(site_id)
    units = [sorted(v) for v in groups.values()]
    # 按单元规模降序、再按服务区编号升序，保证输出稳定可复现
    units.sort(key=lambda u: (-len(u), u))
    return units


# ---------------------------------------------------------------- 资源需求


def peak_overlap(intervals: Iterable[tuple[float, float]]) -> int:
    """最大同时占用数。区间左闭右开：同一时刻释放的资源可立即被下一任务使用。

    区间图是完美图，色数等于最大团数，也就等于最大重叠数。因此按开始时刻贪心分配
    "最早空闲泳道"恰好用满这个数，且不可能更少——这就是该组该类资源的最少配置。

    **端点按毫秒量化后再比较**：上一架次的"返回 + 充满"与本架次的"领用"在数学上应当
    恰好相等（列表调度正是照着这个等式排的），但两者分别由加法和减法算出，浮点尾数
    可能差 1e-6 s。不量化就会把这种无缝衔接判成重叠，虚增一组电池（实测 C 型电池
    峰值被算成 5 而实际只需 4，恰好卡在库存 4 上）。
    """
    events: list[tuple[float, int]] = []
    for start, end in intervals:
        events.append((round(start, 3), 1))
        events.append((round(end, 3), -1))
    events.sort()                      # 同刻 -1 排在 +1 前 → 左闭右开
    current = best = 0
    for _, delta in events:
        current += delta
        best = max(best, current)
    return best


def assign_lanes(intervals: Iterable[tuple[float, float, str]]) -> dict[str, int]:
    """按开始时刻贪心分配"最早空闲泳道"，返回 {任务标识: 资源编号(从 1 起)}。

    泳道号就是问题四要求提交的"具体资源编号"：第 k 条泳道 = 第 k 架飞机 / 第 k 块电池。
    区间图是完美图，贪心泳道数恰好等于最大重叠数，因此编号不会超过 :func:`peak_overlap`
    给出的最少配置。端点同样按毫秒量化，避免无缝衔接被误判成重叠。
    """
    free: list[float] = []
    order: dict[str, int] = {}
    for start, end, tag in sorted(intervals,
                                  key=lambda x: (round(x[0], 3), round(x[1], 3))):
        begin, finish = round(start, 3), round(end, 3)
        slot = next((i for i, f in enumerate(free) if f <= begin + 1e-9), None)
        if slot is None:
            free.append(finish)
            slot = len(free) - 1
        else:
            free[slot] = finish
        order[tag] = slot + 1
    return order




def enumerate_partitions(m: int, k: int) -> list[list[list[int]]]:
    """枚举 *m* 个单元分成 *k* 组、组无标签且非空的全部方案（受限增长串）。

    固定首个单元进入第 1 组、按首次出现次序命名其余组，天然消除组名互换的对称重复。
    """
    out: list[list[list[int]]] = []
    groups: list[list[int]] = [[0]]

    def rec(index: int) -> None:
        if index == m:
            if len(groups) == k:
                out.append([list(g) for g in groups])
            return
        for group in groups:
            group.append(index)
            rec(index + 1)
            group.pop()
        if len(groups) < k:
            groups.append([index])
            rec(index + 1)
            groups.pop()

    if k == 1:
        return [[list(range(m))]] if m >= 1 else []
    rec(1)
    return out



