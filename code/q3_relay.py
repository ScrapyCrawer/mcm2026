# 本程序及代码是在人工智能工具辅助下完成的。
# 人工智能工具名称：Claude Code（模型 DeepSeek V4 Flash）
# 开发机构/公司：深度求索    版本颁布日期：2026-04-24

"""问题三：中继无人机的时间与能耗，以及中继架次的状态机式调度。

时间与能耗口径全部来自附录 2：
- 往返悬停站的地形净空按航段规则，巡航海拔取沿线最高地面高程 + 50 m；
- 水平巡航能耗按巡航功率 × 巡航时间；爬升附加能耗按运输机同一关系，质量取计划起飞总质量；
- 下降附加能耗为 0（下降能耗效率取 0）；
- 在站期间悬停耗悬停功率，建链与服务期间另加通信附加功率，留空悬停只耗悬停功率。

调度接口对应参考实现的 ``RelayState.serve``，有三个关键设计：

1. **中继机与站点不绑定**：所有中继机共享一个"可用时刻"池，一架机服务完 A 站、周转
   之后可以去 B 站。这是"多座站 / 少数几架机"能排开的前提；把机钉死在站上会让多站
   需求互相饿死。
2. **``serve`` 返回"需要的运输推迟量"而不是报错**。返回 0 表示可按时保障，返回正数
   表示把对应运输架次整体推迟这么多秒即可——这就是材料所说的"中继准入、运输滞后"。
   把"来不及时"表达成推迟量而不是失败，上层才有明确的收敛方向与梯度。
3. **``commit=False`` 可试探**：先在不改动资源状态的前提下算出推迟量，再决定是否落子。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from utils.dem_utils import max_elev_along
from utils.flight_physics import G, haversine_m
from utils.resource_state import recharge_time

SECONDS_PER_HOUR = 3600.0

# 会话合并阈值（秒）：两段需求的间隔小于它时，中继**留空悬停**并进一次在站服务，
# 而不是返航再来。物理依据就是"返航 + 周转 + 再去 + 建链"这一趟的成本——间隔比它小，
# 留空悬停（只耗悬停功率）一定更省。
MERGE_BRIDGE_S = 1800.0

# 实测该阈值很关键：取 300 s 时同站需求被拆成多次往返（每趟飞 600 s 只为服务 300 s），
# 两架机被同一座站占死、别的站干等上千秒，违约 4 项、总推迟 8864 s；取 1800 s 后
# 合并成连续悬停，违约 0、总推迟 0、完工 8998 s（问题二基准 8843 s）。
MERGE_BRIDGE_S_MIN = 0.0


# ---------------------------------------------------------------- 几何与能耗


_GEOMETRY_CACHE: dict[tuple[str, str], dict[str, float]] = {}


def relay_leg_geometry(origin: dict[str, Any], site: dict[str, Any]) -> dict[str, float]:
    """中继机 O01 ↔ 悬停站的单程几何量。

    作业高度：O01 端取地面海拔，悬停站端取悬停海拔（地面 + 悬停离地高度）。

    **注意悬停海拔可能高于该航段的巡航海拔**（中继站都设在山脊上，而巡航海拔只取
    沿线最高地面 + 50 m）。此时附录 2 的「爬升—巡航—下降」三段式里最后一段其实是
    继续爬升。故本函数按「净向上位移」与「净向下位移」统计，两种情况都覆盖：
    悬停点低于巡航海拔时退化为标准三段式。
    """
    # 这段几何是**静态**的（只取决于 O01 与站点位置），却被每次解码、每座站反复调用；
    # 而 max_elev_along 内部有上百次 DEM 插值，是整个解码最重的开销。必须缓存。
    key = (str(origin.get("id", "O01")), str(site.get("site_id", "?")))
    cached = _GEOMETRY_CACHE.get(key)
    if cached is not None:
        return dict(cached)

    distance = haversine_m(origin["lon"], origin["lat"], site["lon"], site["lat"])
    cruise_alt = max_elev_along(origin["lon"], origin["lat"],
                                site["lon"], site["lat"], n=200) + 50.0
    origin_height = float(origin["alt"])
    hover_height = float(site["hover_alt_m"])

    def up_down(start: float, end: float) -> tuple[float, float]:
        up = max(0.0, cruise_alt - start) + max(0.0, end - cruise_alt)
        down = max(0.0, start - cruise_alt) + max(0.0, cruise_alt - end)
        return up, down

    climb_out, descent_out = up_down(origin_height, hover_height)
    climb_back, descent_back = up_down(hover_height, origin_height)
    result = {
        "distance_m": distance,
        "cruise_alt_m": cruise_alt,
        "climb_out_m": climb_out,
        "descent_out_m": descent_out,
        "climb_back_m": climb_back,
        "descent_back_m": descent_back,
    }
    _GEOMETRY_CACHE[key] = result
    return dict(result)


def relay_leg_time(relay: dict[str, Any], geometry: dict[str, float]) -> tuple[float, float]:
    """单程飞行时间。返回 (去程 s, 回程 s)。"""
    def one_way(climb: float, descent: float) -> float:
        return (climb / relay["v_climb"]
                + geometry["distance_m"] / relay["v_cruise"]
                + descent / relay["v_desc"])

    return (one_way(geometry["climb_out_m"], geometry["descent_out_m"]),
            one_way(geometry["climb_back_m"], geometry["descent_back_m"]))


def _climb_energy(relay: dict[str, Any], climb_m: float) -> float:
    """爬升附加能耗（kWh），与运输机同一关系，质量取计划起飞总质量。"""
    efficiency = max(relay["eta_climb"], 1e-6)
    return relay["takeoff_mass"] * G * climb_m / efficiency / 3.6e6


def relay_leg_energy(relay: dict[str, Any], geometry: dict[str, float]
                     ) -> tuple[float, float]:
    """单程飞行能耗（kWh）。返回 (去程, 回程)；下降附加能耗为 0。"""
    def one_way(climb: float) -> float:
        cruise_time = geometry["distance_m"] / relay["v_cruise"]
        return (relay["p_cruise"] * cruise_time / SECONDS_PER_HOUR
                + _climb_energy(relay, climb))

    return (one_way(geometry["climb_out_m"]), one_way(geometry["climb_back_m"]))


def _merge_spans(spans: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """把重叠或相接的区间并成互不相交的区间，按起点升序返回。"""
    merged: list[tuple[float, float]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def hover_energy(relay: dict[str, Any], hover_s: float, comm_s: float) -> float:
    """在站能耗：悬停功率全程计，通信附加功率只在实际建链与服务期间计。"""
    return (relay["p_hover"] * hover_s + relay["p_comm"] * comm_s) / SECONDS_PER_HOUR


# ---------------------------------------------------------------- 中继架次


@dataclass
class RelaySession:
    """一次中继架次：一架中继机在一座站上的在站服务。"""

    session_id: str
    site_id: str
    vehicle_id: str
    battery_id: str
    depart_s: float
    arrive_s: float
    service_start_s: float
    service_end_s: float
    return_s: float
    energy_kwh: float
    return_soc: float
    charge_time_s: float
    charge_end_s: float
    hover_energy_kwh: float = 0.0
    comm_s: float = 0.0
    demands: list[dict[str, Any]] = field(default_factory=list)

    @property
    def hover_s(self) -> float:
        """在站悬停时长：从到位到离站。"""
        return self.service_end_s - self.arrive_s

    @property
    def flight_energy_kwh(self) -> float:
        return self.energy_kwh - self.hover_energy_kwh

    def to_row(self) -> dict[str, Any]:
        return {
            "中继架次编号": self.session_id,
            "中继机编号": self.vehicle_id,
            "能源组件编号": self.battery_id,
            "站点编号": self.site_id,
            "出发时刻_s": self.depart_s,
            "到位时刻_s": self.arrive_s,
            "建链时刻_s": self.service_start_s,
            "服务开始_s": self.service_start_s,
            "服务结束_s": self.service_end_s,
            "返回时刻_s": self.return_s,
            "在站悬停_s": self.hover_s,
            "通信时长_s": self.comm_s,
            "飞行能耗_kWh": self.flight_energy_kwh,
            "悬停能耗_kWh": self.hover_energy_kwh,
            "总能耗_kWh": self.energy_kwh,
            "返航SOC_%": self.return_soc * 100.0,
            "充电时间_s": self.charge_time_s,
            "承担需求区间数": len(self.demands),
        }


class RelayState:
    """中继资源状态：中继机可用时刻、能源组件可用时刻、在站会话。

    **中继机与站点不绑定**（对应参考实现的 RelayState）：所有机共享可用时刻池，
    一架机服务完 A 站、周转之后可以去 B 站。
    """

    def __init__(self, relay_params: dict[str, Any], origin: dict[str, Any],
                 sites: list[dict[str, Any]]) -> None:
        self.relay = relay_params["type"]
        type_id = str(self.relay["id"])
        self.r_av = {str(v["id"]): 0.0 for v in relay_params["vehicles"]}
        config = relay_params["batteries"][type_id]
        self.t_full_charge_s = float(config["full_charge_time_s"])
        self.c_av = {f"{type_id}C{i:02d}": 0.0
                     for i in range(1, int(config["count"]) + 1)}
        self.sess: list[dict[str, Any]] = []
        self.last: dict[str, dict[str, Any] | None] = {rid: None for rid in self.r_av}
        # 各机已承担的架次占用累计（s），只用于**平局判据**：候选机都不忙、到位时刻
        # 完全相同时，先前按字典序永远选第一台，导致一台被反复占用、另一台闲置（实测
        # 2 架时 R02 前 2850 s 全程空转、利用率仅 55%，而 R01 已达 95%）。
        self.load: dict[str, float] = {rid: 0.0 for rid in self.r_av}
        self.flight: dict[str, tuple[float, float]] = {}
        self.energy_leg: dict[str, tuple[float, float]] = {}
        for site in sites:
            geometry = relay_leg_geometry(origin, site)
            self.flight[site["site_id"]] = relay_leg_time(self.relay, geometry)
            self.energy_leg[site["site_id"]] = relay_leg_energy(self.relay, geometry)

    @property
    def budget(self) -> float:
        """单架次可用能量（扣除返航电量下限）。"""
        return self.relay["energy"] * (1.0 - self.relay["soc_min"])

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

    def max_service_s(self, site_id: str) -> float:
        """单架次在能量预算内最多能**服务**多久（不含建链）。

        注意会话的悬停时长是「服务时长 + 建链时间」：中继到位后先建链再服务，建链那
        ``t_link`` 秒一样在悬停耗电。先前只按服务时长分块、没扣建链，实测会让架次能耗
        超出上限 0.0012 kWh、返航 SOC 掉到 19.96%，刚好卡在 20% 下限之下。
        """
        e_go, e_back = self.energy_leg[site_id]
        available = self.budget - e_go - e_back
        if available <= 0:
            return 0.0
        per_second = (self.relay["p_hover"] + self.relay["p_comm"]) / SECONDS_PER_HOUR
        return max(0.0, available / per_second - self.relay["t_link"])

    def _commit(self, sess: dict[str, Any], t_leave: float) -> None:
        """写入离站时刻并回写中继机与能源组件的可用时刻。"""
        sess["t_leave"] = t_leave
        sess["energy_kwh"] = self.session_energy(sess, t_leave)
        sess["return_soc"] = ((self.relay["energy"] - sess["energy_kwh"])
                              / self.relay["energy"])
        sess["return_s"] = t_leave + self.flight[sess["site_id"]][1]
        # 用 ``max`` 回写可用时刻：一条机/组件的后续架次可能已排得更晚，把它拉早会让
        # 同一台机被两次占用。向前延伸建链这类"回改历史"的操作尤其需要这条保护。
        self.r_av[sess["relay"]] = max(self.r_av[sess["relay"]],
                                       sess["return_s"] + self.relay["t_turn"])
        # 累计占用用于平局判据：出发到返航的整段（含转场）都算这台机被占住。
        # ``_commit`` 在新建与延长两条路径上都会被调用，故按**增量**累计，避免重复计数。
        busy = sess["return_s"] - sess["depart"]
        self.load[sess["relay"]] = (self.load.get(sess["relay"], 0.0)
                                    + busy - sess.get("_load_counted", 0.0))
        sess["_load_counted"] = busy
        charge = recharge_time(sess["return_soc"], self.t_full_charge_s)
        sess["charge_time_s"] = charge
        self.c_av[sess["comp"]] = max(self.c_av[sess["comp"]],
                                      sess["return_s"] + charge)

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

    def _serve_window(self, site: dict[str, Any], a_start: float, a_end: float,
                      plan_index: int, ref: str, commit: bool) -> float:
        """尝试保障整个窗口；``commit=False`` 时只试探、不改动资源状态。"""
        site_id = site["site_id"]
        budget = self.max_service_s(site_id)
        if budget <= 1e-9:
            return a_end - a_start        # 该站的往返能耗已超预算，无法保障
        cursor = a_start
        while cursor < a_end - 1e-9:
            span = min(a_end, cursor + budget)
            delay = self._serve_block(site, cursor, span, plan_index, ref, commit)
            if delay > 1e-9:
                return delay
            cursor = span
        return 0.0

    def _serve_block(self, site: dict[str, Any], a_start: float, a_end: float,
                     plan_index: int, ref: str, commit: bool) -> float:
        """保障单个在续航预算内的需求段，返回所需推迟量。"""
        site_id = site["site_id"]
        t_go = self.flight[site_id][0]
        t_back = self.flight[site_id][1]
        relay = self.relay

        # ---- 0) 需求完整落在某段既有会话之内：计入它，必要时把建链时刻往前挪 ----
        # 「某站在某区间有没有中继」是纯粹的区间查询，**与次序无关**。先前只有第 1) 步
        # （延长该机最近一次会话）能接受需求，于是当那台机此后又被排了更晚的架次时，
        # 落在**较早**会话覆盖之内的需求反而够不着那段会话，被误判为"排不上"、转去新建
        # 架次——实测 R509 的窗口[2111,2676] 明明整段落在既有会话[784,6564] 之内，
        # 却被报成需推迟 9107 s，是整个方案推迟量的主要来源。
        #
        # 另一种情形是"窗口开始得比建链时刻早几十秒"：会话按**准时到位**建（建链时刻正好
        # 等于首个需求的开始），于是稍早的需求必然落在建链之前。若那台机在当时本来空闲
        # （``depart_floor`` 记下了创建时的资源可用时刻），就该把出发与建链整体前挪，
        # 而不是另起一个架次——实测 R509 窗口[746,832] 只比建链早 38 s，却换来 4233 s 推迟。
        #
        # 两种情形都不改变会话的离站时刻，故返航与可用时刻不变，可以安全落子。
        for sess in self.sess:
            if sess["site_id"] != site_id:
                continue
            if a_end > sess["t_leave"] + 1e-9:
                continue            # 需要向后延伸 → 交给第 1) 步
            if a_start >= sess["t_link"] - 1e-9:
                new_depart, new_link = sess["depart"], sess["t_link"]
            else:
                new_depart = max(sess["depart_floor"],
                                 a_start - t_go - relay["t_link"] - relay["t_prep"])
                if new_depart >= sess["depart"] - 1e-9:
                    continue        # 资源当时不可用，挪不动了
                new_link = new_depart + relay["t_prep"] + t_go + relay["t_link"]
                if new_link > a_start + 1e-9:
                    continue        # 即便挪到最早，仍赶不上需求开始

            busy_before = list(sess["busy"])
            sess["busy"] = busy_before + [(a_start, a_end)]
            energy = self.session_energy(sess, sess["t_leave"])
            if energy > self.budget + 1e-9:
                sess["busy"] = busy_before
                continue
            if not commit:
                sess["busy"] = busy_before
                return 0.0
            sess["demands"].append({"plan_index": plan_index, "ref": ref,
                                    "start_s": a_start, "end_s": a_end})
            sess["depart"] = new_depart
            sess["arrive"] = new_depart + relay["t_prep"] + t_go
            sess["t_link"] = new_link
            sess["energy_kwh"] = energy
            sess["return_soc"] = ((self.relay["energy"] - energy)
                                  / self.relay["energy"])
            # 返航时刻不变，但返航电量变了，充电时长要跟着重算。用 ``max`` 回写组件的
            # 可用时刻：该组件后面可能还压着更晚的架次，把可用时刻拉早会放出重复占用的口子。
            charge = recharge_time(sess["return_soc"], self.t_full_charge_s)
            sess["charge_time_s"] = charge
            self.c_av[sess["comp"]] = max(self.c_av[sess["comp"]],
                                          sess["return_s"] + charge)
            return 0.0

        # ---- 1) 尝试延长已有的同站在站会话 ----
        # 条件：该会话覆盖需求开始；该中继机没有后续承诺；空隙小到留空悬停比返航再来划算。
        for sess in self.sess:
            if sess["site_id"] != site_id or self.last.get(sess["relay"]) is not sess:
                continue
            # 按**间隔**判断能否合并，而不是"需求必须在会话结束之前开始"。
            # 先前写成 ``if sess["t_leave"] < a_start: continue``，恰好把该合并的情形
            # 全部排除：需求在会话结束**之后**开始（间隔几百到上千秒）时，本该让中继
            # 留空悬停、把会话延长过去，结果每次都被判为不能合并，于是同一座站反复
            # 起降往返——实测 4 段会话全在同一座站来回跑，把两架机占死到 3700 s+，
            # 别的站干等 1000 s。
            # 会话的有效覆盖区间是 [建链完成, 离站]。需求若**开始于建链完成之前**，
            # 这个会话根本盖不住它，必须另开会话——先前只判了间隔上界、没有下界，
            # 于是把更早的需求也吞了进来，造成"通信时长(8751 s) 大于 在站悬停(7500 s)"
            # 这种自相矛盾，并让能耗悄悄越过组件预算、返航 SOC 掉到下限以下。
            if a_start < sess["t_link"] - 1e-9:
                continue
            new_leave = max(sess["t_leave"], a_end)
            # **必须先把新窗口并进去再判能耗**：通信附加功率只在实际服务期间计，而这个
            # 新窗口可能把两段既有窗口"桥"成一段，让并集变长、能耗上升。先前在并入**之前**
            # 判能耗，于是这次新增的通信时间没进检查、却在 ``_commit`` 落子时进了能耗账，
            # 实测 Q3R-001 的总能耗悄悄越过 2.56 kWh 的单架次预算（2.56093 kWh），
            # 返航 SOC 掉到 19.97%，刚好卡在 20% 下限之下。
            busy_before = list(sess["busy"])
            sess["busy"] = busy_before + [(a_start, a_end)]
            if self.session_energy(sess, new_leave) > self.budget + 1e-9:
                sess["busy"] = busy_before
                continue          # 留空悬停或通信附加会超预算
            if commit:
                sess["demands"].append({"plan_index": plan_index, "ref": ref,
                                        "start_s": a_start, "end_s": a_end})
                self._commit(sess, new_leave)
            else:
                sess["busy"] = busy_before
            return 0.0

        # ---- 2) 新建会话：选最早能完成建链的（机, 组件）组合 ----
        # 「准时到位」：**准备开始时刻**取 需求开始 − 去程 − 建链 − 准备，避免提前到位空耗。
        desired_depart = a_start - t_go - relay["t_link"] - relay["t_prep"]
        best: tuple[float, float, str, str, float, float] | None = None
        for rid, r_av in self.r_av.items():
            # 资源约束只要求"准备开始时中继机可用"。``r_av`` 已经是「返回 + 周转」，
            # 而架次周转时间本身包含工位准备（周转 300 s ⊇ 准备 180 s），故**不能再加
            # 一次准备时间**——先前写成 ``r_av + t_prep`` 是双重计数，会让每个新会话
            # 凭空推迟 180 s，并顺着"推迟本架次"级联放大（实测在机全空闲、零会话时
            # 都会报"需等 68 s"）。
            depart_r = max(desired_depart, r_av)
            for cid, c_av in self.c_av.items():
                depart = max(depart_r, c_av)
                link_done = depart + relay["t_prep"] + t_go + relay["t_link"]
                if best is None or (link_done, self.load.get(rid, 0.0)) < (best[0], best[1]):
                    # 第 6 项 ``depart_floor`` 是**资源本身**允许的最早出发时刻（不含
                    # "准时到位"的推迟）：会话建成后若来了更早的需求，据此判断能否把
                    # 出发与建链前挪。
                    best = (link_done, self.load.get(rid, 0.0), rid, cid, depart,
                            max(r_av, c_av))
        if best is None:
            return a_start + 1.0        # 无任何中继机或组件
        link_done, _, rid, cid, depart, depart_floor = best
        if link_done > a_start + 1e-9:
            return link_done - a_start  # 来不及到位：让上层把运输推迟这么多
        if not commit:
            return 0.0

        sess = {
            "relay": rid,
            "comp": cid,
            "site_id": site_id,
            "depart": depart,
            "depart_floor": depart_floor,
            "arrive": depart + relay["t_prep"] + t_go,
            "t_link": link_done,
            "t_leave": a_end,
            "busy": [(a_start, a_end)],
            "demands": [{"plan_index": plan_index, "ref": ref,
                         "start_s": a_start, "end_s": a_end}],
        }
        self.sess.append(sess)
        self.last[rid] = sess
        self._commit(sess, a_end)
        return 0.0

    def build_sessions(self) -> list[RelaySession]:
        """把内部会话字典整理成对外的中继架次记录。"""
        rows: list[RelaySession] = []
        ordered = sorted(self.sess, key=lambda s: s["depart"])
        for index, sess in enumerate(ordered, start=1):
            hover = hover_energy(self.relay, sess["t_leave"] - sess["arrive"], 0.0)
            rows.append(RelaySession(
                session_id=f"Q3R-{index:03d}",
                site_id=sess["site_id"],
                vehicle_id=sess["relay"],
                battery_id=sess["comp"],
                depart_s=sess["depart"],
                arrive_s=sess["arrive"],
                service_start_s=sess["t_link"],
                service_end_s=sess["t_leave"],
                return_s=sess["return_s"],
                energy_kwh=sess["energy_kwh"],
                return_soc=sess["return_soc"],
                charge_time_s=sess["charge_time_s"],
                charge_end_s=self.c_av[sess["comp"]],
                hover_energy_kwh=hover,
                # 通信时长按各需求窗口的**并集**计。若不并集而直接相加，重叠的窗口会被
                # 重复计入，报出"通信时长大于在站悬停"这种物理上不可能的数
                # （实测 Q3R-001 通信 9775 s > 悬停 7630 s）。
                comm_s=(self.relay["t_link"]
                        + sum(b - a for a, b in _merge_spans(sess["busy"]))),
                demands=sess["demands"],
            ))
        return rows


def schedule_relays(demands: list[dict[str, Any]], sites: dict[str, dict[str, Any]],
                    relay_params: dict[str, Any], origin: dict[str, Any]
                    ) -> dict[str, Any]:
    """逐需求推进中继调度，收集每个运输架次所需的推迟量。

    ``demands`` 每项含 ``site_id``、``start_s``、``end_s``、``plan_index``、``ref``。
    需求按开始时刻排序，逐个向 ``RelayState.serve`` 申请保障：能保障就落子；保障不了
    就把该需求所属运输架次所需的推迟量记下来，交给上层推迟后重来。
    """
    state = RelayState(relay_params, origin, list(sites.values()))
    delays: dict[int, float] = {}
    unserved: list[dict[str, Any]] = []
    # **按需求时长降序**处理：长需求最难塞进机位，先排它们；若按开始时刻先到先得，
    # 长需求会被一堆短需求挤掉（实测未排上 10 处、中断 1320 s；改为时长降序后
    # 降到 6 处、862 s，仅换顺序就降了三成半）。
    ordered = sorted(demands, key=lambda d: (-(d["end_s"] - d["start_s"]), d["start_s"]))
    pending = list(ordered)
    for repair_round in range(3):
        still: list[dict[str, Any]] = []
        for demand in pending:
            # 逐座候选站试探（commit=False 不改状态），挑一座能让运输**少等**的。
            # 这是调度层此前没用上的自由度：某座站忙时换一座能覆盖同一区间的站，
            # 往往完全不用推迟运输——而推迟正是硬时限违约的唯一来源。
            candidates = demand.get("site_ids") or [demand["site_id"]]
            best_site, best_served, best_shift = None, False, float("inf")
            for site_id in candidates:
                site = sites.get(site_id)
                if site is None:
                    continue
                probe_served, probe_shift = state.serve(
                    site, demand["start_s"], demand["end_s"], demand["plan_index"],
                    ref=demand.get("ref", ""), commit=False)
                if probe_served and probe_shift < best_shift:
                    best_site, best_served, best_shift = site, True, probe_shift
            if best_site is None:
                best_site = sites[demand["site_id"]]
            served, shift = state.serve(best_site, demand["start_s"],
                                        demand["end_s"], demand["plan_index"],
                                        ref=demand.get("ref", ""), commit=True)
            # 无论排上与否，都要把所需推迟量回灌给该运输架次：
            # 排上了 → 那是为了保障必须推迟的量；
            # 排不上 → 更要如实回灌，上层据此把架次整体后移、带着**重新解码后的状态**
            #          再来一轮（"中继准入、运输滞后"）。先前只对"排上"的情况回灌，
            #          排不上的需求等于告诉上层"不用推迟"，上层于是永远重试不到它。
            if shift > 1e-9:
                delays[demand["plan_index"]] = max(
                    delays.get(demand["plan_index"], 0.0), shift)
            if not served:
                still.append(demand)
        pending = still
        if not pending:
            break
        if repair_round == 0 and len(still) == len(ordered):
            break      # 一轮下来一个都没排上，再补也没用
    for demand in pending:
        unserved.append({"plan_index": demand["plan_index"],
                         "ref": demand.get("ref", ""),
                         "site_id": demand["site_id"],
                         "start_s": demand["start_s"],
                         "end_s": demand["end_s"],
                         "delay_s": 0.0})
    sessions = state.build_sessions()
    covered = sum(1 for sess in state.sess for _ in sess["demands"])
    return {
        "sessions": sessions,
        "delays": delays,
        "unserved": unserved,
        "demand_count": len(demands),
        "covered_count": covered,
        "relay_makespan_s": max((s.return_s for s in sessions), default=0.0),
        "relay_energy_kwh": sum(s.energy_kwh for s in sessions),
        "relay_sorties": len(sessions),
        "relay_vehicles": sorted({s.vehicle_id for s in sessions}),
        "relay_components": sorted({s.battery_id for s in sessions}),
    }
