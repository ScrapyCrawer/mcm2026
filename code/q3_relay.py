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

    def session_energy(self, sess: dict[str, Any], t_leave: float) -> float:
        """某会话延长到 ``t_leave`` 时的总能耗：飞行 + 悬停 + 通信附加。"""
        e_go, e_back = self.energy_leg[sess["site_id"]]
        hover_s = t_leave - sess["arrive"]
        comm_s = self.relay["t_link"] + sum(b - a for a, b in sess["busy"])
        return e_go + e_back + hover_energy(self.relay, hover_s, comm_s)

    def max_service_s(self, site_id: str) -> float:
        """单架次在能量预算内最多能悬停服务多久。"""
        e_go, e_back = self.energy_leg[site_id]
        available = self.budget - e_go - e_back
        if available <= 0:
            return 0.0
        per_second = (self.relay["p_hover"] + self.relay["p_comm"]) / SECONDS_PER_HOUR
        return available / per_second

    def _commit(self, sess: dict[str, Any], t_leave: float) -> None:
        """写入离站时刻并回写中继机与能源组件的可用时刻。"""
        sess["t_leave"] = t_leave
        sess["energy_kwh"] = self.session_energy(sess, t_leave)
        sess["return_soc"] = ((self.relay["energy"] - sess["energy_kwh"])
                              / self.relay["energy"])
        sess["return_s"] = t_leave + self.flight[sess["site_id"]][1]
        self.r_av[sess["relay"]] = sess["return_s"] + self.relay["t_turn"]
        charge = recharge_time(sess["return_soc"], self.t_full_charge_s)
        sess["charge_time_s"] = charge
        self.c_av[sess["comp"]] = sess["return_s"] + charge

    def serve(self, site: dict[str, Any], a_start: float, a_end: float,
              plan_index: int, ref: str = "", commit: bool = True,
              max_shift_rounds: int = 12) -> tuple[bool, float]:
        """让该站在 ``[a_start, a_end]`` 有中继在站，返回**需要的运输推迟量**。

        **返回 (是否排上, 所需推迟量)**——这两个信息必须分开，不能把"排上了但要推迟
        300 s"和"完全排不上"混为一谈：先前只用"推迟量 > 0"判断未排上，导致大量
        **已经排上、只是需要推迟**的需求被误记成通信中断，中断量被严重高估。

        两个设计要点，都是收敛性的关键：

        1. **就地重试**，而不是把"排不上"抛回上层跨轮次重来。抛回去的话，重解码时别的
           需求会抢走它本该占的机位（失败时不落子），于是它回来又排不上，来回振荡——
           实测覆盖数在 37/42/43/39/44 之间反复，加到 6 架机也收不敛。
        2. **单次尝试原子化**：先用 ``commit=False`` 把整个窗口的每一段都试探一遍，
           全部能排上才统一落子。否则前几段落了子、后续段落失败时状态已被改动，
           挪窗口重试会**重复占用机位**，资源账目自相矛盾。

        需求若超出单架次续航，会按续航切成多段、由后续架次接力。
        """
        shift = 0.0
        for _ in range(max_shift_rounds):
            delay = self._serve_window(site, a_start + shift, a_end + shift,
                                       plan_index, ref, commit=False)
            if delay <= 1e-9:
                if commit:
                    self._serve_window(site, a_start + shift, a_end + shift,
                                       plan_index, ref, commit=True)
                return True, shift
            shift += delay
        return False, shift     # 反复挪位仍排不上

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

        # ---- 1) 尝试延长已有的同站在站会话 ----
        # 条件：该会话覆盖需求开始；该中继机没有后续承诺；空隙小到留空悬停比返航再来划算。
        for sess in self.sess:
            if sess["site_id"] != site_id or self.last.get(sess["relay"]) is not sess:
                continue
            if sess["t_leave"] < a_start - 1e-9:
                continue
            bridge = t_back + relay["t_turn"] + relay["t_prep"] + t_go + relay["t_link"]
            if a_end - sess["t_leave"] > bridge:
                continue          # 空隙太大，返航再来更省
            new_leave = max(sess["t_leave"], a_end)
            if self.session_energy(sess, new_leave) > self.budget + 1e-9:
                continue          # 留空悬停会超预算
            if commit:
                sess["busy"].append((a_start, a_end))
                sess["demands"].append({"plan_index": plan_index, "ref": ref,
                                        "start_s": a_start, "end_s": a_end})
                self._commit(sess, new_leave)
            return 0.0

        # ---- 2) 新建会话：选最早能完成建链的（机, 组件）组合 ----
        # 「准时到位」：出发时刻取 需求开始 − 去程 − 建链 − 准备，避免提前到位空耗。
        desired_depart = a_start - t_go - relay["t_link"] - relay["t_prep"]
        best: tuple[float, str, str, float] | None = None
        for rid, r_av in self.r_av.items():
            depart_r = max(desired_depart, r_av + relay["t_prep"])
            for cid, c_av in self.c_av.items():
                depart = max(depart_r, c_av)
                link_done = depart + relay["t_prep"] + t_go + relay["t_link"]
                if best is None or link_done < best[0]:
                    best = (link_done, rid, cid, depart)
        if best is None:
            return a_start + 1.0        # 无任何中继机或组件
        link_done, rid, cid, depart = best
        if link_done > a_start + 1e-9:
            return link_done - a_start  # 来不及到位：让上层把运输推迟这么多
        if not commit:
            return 0.0

        sess = {
            "relay": rid,
            "comp": cid,
            "site_id": site_id,
            "depart": depart,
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
                comm_s=self.relay["t_link"] + sum(b - a for a, b in sess["busy"]),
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
            served, shift = state.serve(sites[demand["site_id"]], demand["start_s"],
                                        demand["end_s"], demand["plan_index"],
                                        ref=demand.get("ref", ""), commit=True)
            if served:
                # 排上了：把所需推迟量回灌给该运输架次，需求本身不算中断
                delays[demand["plan_index"]] = max(
                    delays.get(demand["plan_index"], 0.0), shift)
            else:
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
