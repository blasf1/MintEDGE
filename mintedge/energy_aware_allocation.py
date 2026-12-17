import math
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import settings
from mintedge import AllocationStrategy, BaseStation, Infrastructure, Service

ACTIVE, STANDBY, OFF = "active", "standby", "off"
EPS = 1e-9

Flow = Tuple[str, str]  # (source BS name, service name)


class Plan:
    """Tentative allocation for one interval: which requests go where, and the
    CPU share and link capacity they reserve."""
    # gotts fix this

    def __init__(self):
        # placed[dst][service][src] = (req/s, time left for computing in s)

        self.placed = defaultdict(lambda: defaultdict(dict))
        self.share = defaultdict(dict)  # share[dst][service]: minimum CPU share
        self.link_bps = defaultdict(float)  # reserved bps per link

    def copy(self) -> "Plan":
        new = Plan()
        for dst, servs in self.placed.items():
            for serv, flows in servs.items():
                new.placed[dst][serv] = dict(flows)
        for dst, shares in self.share.items():
            new.share[dst] = dict(shares)
        new.link_bps.update(self.link_bps)
        return new

    def used_cpu(self, dst: str) -> float:
        return sum(self.share[dst].values())

    def flows_on(self, dst: str) -> List[Tuple[Flow, int]]:
        return [
            ((src, serv), req)
            for serv, flows in self.placed[dst].items()
            for src, (req, _) in flows.items()
        ]


class EnergyAwareAllocation(AllocationStrategy):
    """Keeps as few servers on as possible while meeting the deadlines.
    See docs/DESIGN.md: D1-D4 and D7-D9."""

    __slots__ = [
        "state",
        "idle_since",
        "importance",
        "radio",
        "last_stats",
    ]

    def __init__(self, infr: Infrastructure):
        super().__init__(infr)
        servers = [bs.name for bs in infr.bss.values() if bs.server is not None]
        # All the servers start on, but empty
        self.state = {name: STANDBY for name in servers}
        self.idle_since = {name: infr.env.now for name in servers}
        self.importance = {name: 0.0 for name in servers}
        self.radio = {}  # type: Dict[Flow, float]
        # All the keys exist from the start: they become columns of the results
        self.last_stats = self._build_stats({}, Plan(), {}, {})

    def get_allocation(self, demand_matrix: Dict[str, Dict[str, int]]):
        """Allocates the demand of the next interval.

        Args:
            demand_matrix (Dict[str, Dict[str, int]]): Requests/s per BS and service

        Returns:
            Dict[str, int]: on/off state of the servers
            Dict[str, Dict[str, Dict[str, float]]]: Request assignation
            Dict[str, Dict[str, float]]: Resource allocation in servers
        """
        infr = self.infr
        previous_state = dict(self.state)
        demand = {
            (src, serv): demand_matrix[src][serv]
            for src in infr.bss
            for serv in infr.services
            if demand_matrix[src][serv] > 0
        }
        self.importance = self._importance(demand)
        self.radio = {flow: self._radio_delay(*flow) for flow in demand}

        plan = Plan()
        for flow in self._by_slack(demand):
            self._place(plan, flow, demand[flow])

        if settings.CONSOLIDATE:
            plan = self._consolidate(plan)

        self._update_states(plan, previous_state)
        status, assig_mat, alloc_mat = self._build_matrices(plan, demand)
        self.last_stats = self._build_stats(demand, plan, assig_mat, alloc_mat)
        return status, assig_mat, alloc_mat

    def _by_slack(self, demand: Dict[Flow, int]) -> List[Flow]:
        """Flows with the least deadline slack first, then the largest ones"""
        servs = self.infr.services
        return sorted(
            demand,
            key=lambda f: (
                servs[f[1]].max_delay - self.radio[f],
                -demand[f] * servs[f[1]].workload,
                f,
            ),
        )

    def _importance(self, demand: Dict[Flow, int]) -> Dict[str, float]:
        """Closeness (in hops) of each server to the demand, scaled to [0, 1]"""
        ops = defaultdict(float)
        for (src, serv), req in demand.items():
            ops[src] += req * self.infr.services[serv].workload
        total = sum(ops.values())
        if total == 0:
            return {dst: 0.0 for dst in self.state}

        closeness = {}
        for dst in self.state:
            hops = sum(w * len(self.infr.paths[(src, dst)]) for src, w in ops.items())
            closeness[dst] = 1 / (1 + hops / total)
        low, high = min(closeness.values()), max(closeness.values())
        if high - low < EPS:
            return {dst: 1.0 for dst in closeness}
        return {dst: (c - low) / (high - low) for dst, c in closeness.items()}

    def _radio_delay(self, src: str, serv: str) -> float:
        """Uplink delay of the worst user of the service in the BS"""
        bs = self.infr.bss[src]
        service = self.infr.services[serv]
        users = [u for u in bs.users if u.lmbda.get(serv, 0) > 0]
        if not users:  # only possible if the demand is a prediction
            return bs.get_delay(service.input_size)
        return max(bs.get_radio_delays(users, service.input_size, self.infr.services))

    def _time_left(self, flow: Flow, dst: str) -> float:
        """Time left for computing after the radio and the backhaul"""
        src, service = self.infr.bss[flow[0]], self.infr.services[flow[1]]
        backhaul = self.infr.get_path_delay(src, self.infr.bss[dst], service)
        return service.max_delay - self.radio[flow] - backhaul

    @staticmethod
    def _bits(service: Service) -> int:
        return service.input_size + service.output_size

    def _min_share(
        self, flows: Dict[str, Tuple[int, float]], service: Service, dst: BaseStation
    ) -> float:
        """Smallest CPU share that keeps up with the load and the deadlines"""
        if not flows:
            return 0.0
        load = sum(req for req, _ in flows.values())
        time_left = min(t for _, t in flows.values())
        return service.workload * max(load, 1 / time_left) / dst.server.max_cap

    def _extra_share(
        self, plan: Plan, flow: Flow, dst: str, req: int
    ) -> Optional[float]:
        """Extra CPU share needed to place req requests/s of the flow in dst, or
        None if they do not fit (deadline, CPU or links)"""
        src, serv = flow
        service = self.infr.services[serv]

        time_left = self._time_left(flow, dst)
        if time_left <= 0:
            return None

        bps = req * self._bits(service)
        for link in self.infr.paths[(src, dst)]:
            if plan.link_bps[link] + bps > link.capacity:
                return None

        flows = dict(plan.placed[dst][serv])
        flows[src] = (flows.get(src, (0, 0))[0] + req, time_left)
        new_share = self._min_share(flows, service, self.infr.bss[dst])
        extra = new_share - plan.share[dst].get(serv, 0.0)
        return extra if plan.used_cpu(dst) + extra <= 1 + EPS else None

    def _cost(self, flow: Flow, dst: str, req: int, extra: float) -> float:
        """Extra power [W] + lambda [W] * importance * extra CPU share"""
        service = self.infr.services[flow[1]]
        path = self.infr.paths[(flow[0], dst)]
        power = (
            req * service.workload * self.infr.bss[dst].server.op_energy
            + req * self._bits(service) * self.infr.get_path_sigma(path)
        )
        return power + settings.IMPORTANCE_LAMBDA * self.importance[dst] * extra

    def _pick(
        self, plan: Plan, flow: Flow, servers: List[str], req: int
    ) -> Optional[str]:
        """Feasible server with the lowest cost, or None"""
        costs = []
        for dst in servers:
            extra = self._extra_share(plan, flow, dst, req)
            if extra is not None:
                costs.append((self._cost(flow, dst, req, extra), dst))
        return min(costs)[1] if costs else None

    def _in_state(self, state: str) -> List[str]:
        """Servers in the state. The OFF ones, by decreasing importance"""
        servers = [dst for dst, s in self.state.items() if s == state]
        if state == OFF:
            servers.sort(key=lambda dst: (-self.importance[dst], dst))
        return servers

    def _reserve(self, plan: Plan, flow: Flow, dst: str, req: int):
        src, serv = flow
        service = self.infr.services[serv]
        flows = plan.placed[dst][serv]
        flows[src] = (flows.get(src, (0, 0))[0] + req, self._time_left(flow, dst))
        plan.share[dst][serv] = self._min_share(flows, service, self.infr.bss[dst])
        for link in self.infr.paths[(src, dst)]:
            plan.link_bps[link] += req * self._bits(service)

    def _release(self, plan: Plan, flow: Flow, dst: str):
        src, serv = flow
        service = self.infr.services[serv]
        flows = plan.placed[dst][serv]
        req, _ = flows.pop(src)
        plan.share[dst][serv] = self._min_share(flows, service, self.infr.bss[dst])
        for link in self.infr.paths[(src, dst)]:
            plan.link_bps[link] -= req * self._bits(service)

    def _place(self, plan: Plan, flow: Flow, req: int):
        """Places the flow in one server if possible, otherwise splits it. What
        does not fit anywhere is left out, i.e. rejected."""
        for state in (ACTIVE, STANDBY, OFF):
            servers = self._in_state(state)
            if state == OFF:
                dst = next(
                    (
                        d
                        for d in servers
                        if self._extra_share(plan, flow, d, req) is not None
                    ),
                    None,
                )
            else:
                dst = self._pick(plan, flow, servers, req)
            if dst is not None:
                self._reserve(plan, flow, dst, req)
                self.state[dst] = ACTIVE
                return

        # No single server fits the whole flow
        for state in (ACTIVE, STANDBY, OFF):
            servers = self._in_state(state)
            if state != OFF:
                path_len = {d: len(self.infr.paths[(flow[0], d)]) for d in servers}
                servers.sort(key=lambda d: (path_len[d], d))
            for dst in servers:
                part = self._max_fitting(plan, flow, dst, req)
                if part > 0:
                    self._reserve(plan, flow, dst, part)
                    self.state[dst] = ACTIVE
                    req -= part
                if req == 0:
                    return

    def _max_fitting(self, plan: Plan, flow: Flow, dst: str, req: int) -> int:
        """Largest number of requests/s of the flow that fit in dst (bisection)"""
        low, high = 0, int(req)
        while low < high:
            mid = (low + high + 1) // 2
            if self._extra_share(plan, flow, dst, mid) is None:
                high = mid - 1
            else:
                low = mid
        return low

    def _consolidate(self, plan: Plan) -> Plan:
        """Tries to empty the ACTIVE servers, least loaded first, by moving all
        their flows to other ACTIVE servers (drop heuristic)"""
        pending = {d for d in self._in_state(ACTIVE) if plan.used_cpu(d) > 0}
        active = set(pending)
        while pending:
            victim = min(pending, key=lambda d: (plan.used_cpu(d), d))
            pending.remove(victim)
            others = sorted(active - {victim})

            trial = plan.copy()
            flows = dict(trial.flows_on(victim))
            for flow in flows:
                self._release(trial, flow, victim)
            for flow in self._by_slack(flows):
                dst = self._pick(trial, flow, others, flows[flow])
                if dst is None:
                    break
                self._reserve(trial, flow, dst, flows[flow])
            else:
                plan = trial
                active.remove(victim)
        return plan

    def _switch_off_after(self, dst: str) -> float:
        """Seconds in STANDBY before switching off: the break-even time of an
        off period, rounded up to whole orchestrator intervals.
        energy.py charges max + idle power during boot_time after switching off
        and again after switching on, instead of the idle power."""
        server = self.infr.bss[dst].server
        transition = 2 * (server.max_power + server.idle_power) * server.boot_time
        saved = server.idle_power * server.boot_time
        break_even = (transition - saved) / server.idle_power
        interval = settings.ORCHESTRATOR_INTERVAL
        return math.ceil(break_even / interval) * interval

    def _update_states(self, plan: Plan, previous_state: Dict[str, str]):
        """Moves emptied servers to STANDBY, and to OFF once the timer expires.
        Servers that were tentatively used in this call but ended up empty keep
        their previous state, and their timer keeps running."""
        now = self.infr.env.now
        for dst, previous in previous_state.items():
            if plan.flows_on(dst):
                self.state[dst] = ACTIVE
            elif previous == ACTIVE:
                self.state[dst] = STANDBY
                self.idle_since[dst] = now
            elif (
                previous == STANDBY
                and now - self.idle_since[dst] >= self._switch_off_after(dst)
            ):
                self.state[dst] = OFF
            else:
                self.state[dst] = previous

    def _build_matrices(self, plan: Plan, demand: Dict[Flow, int]):
        """Converts the plan into the matrices that the orchestrator expects"""
        status = {name: 0 for name in self.infr.bss}
        assig_mat = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
        alloc_mat = defaultdict(lambda: defaultdict(float))

        for dst, state in self.state.items():
            status[dst] = 0 if state == OFF else 1
            for (src, serv), req in plan.flows_on(dst):
                total = demand[(src, serv)]
                fraction = req / total
                # The simulator floors total * fraction: do not lose a request
                if fraction * total < req:
                    fraction = math.nextafter(fraction, 1)
                assig_mat[src][serv][dst] = fraction

            # Minimum shares, plus an equal part of the leftover CPU
            shares = {serv: s for serv, s in plan.share[dst].items() if s > 0}
            for serv, share in shares.items():
                leftover = max(0.0, 1 - sum(shares.values()))
                alloc_mat[serv][dst] = share + leftover / len(shares)

        return status, assig_mat, alloc_mat

    def _build_stats(self, demand, plan, assig_mat, alloc_mat) -> Dict[str, float]:
        """Flat dictionary that the orchestrator merges into each row of KPIs.
        Slack is the planned one, in seconds, for the worst user of the flow (nan
        if the flow has no demand or was rejected)."""
        states = list(self.state.values())
        placed = sum(r for dst in self.state for _, r in plan.flows_on(dst))
        total = sum(demand.values())
        stats = {
            "servers_active": states.count(ACTIVE),
            "servers_standby": states.count(STANDBY),
            "servers_off": states.count(OFF),
            "planned_acceptance": placed / total if total > 0 else math.nan,
        }
        stats.update({f"importance_{d}": i for d, i in self.importance.items()})
        for src in self.infr.bss:
            for serv, service in self.infr.services.items():
                slack = math.nan
                if (src, serv) in demand and assig_mat[src][serv]:
                    slack = min(
                        self._time_left((src, serv), dst)
                        - self.infr.bss[dst].server.get_delay(
                            alloc_mat[serv][dst], service
                        )
                        for dst in assig_mat[src][serv]
                    )
                stats[f"slack_{src}_{serv}"] = slack
        return stats
