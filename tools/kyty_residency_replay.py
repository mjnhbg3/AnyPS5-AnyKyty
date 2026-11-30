import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
import io
import json
from pathlib import Path


PREFIX = "[kyty-residency] "
NO_CHUNK = (1 << 32) - 1
MAX_BYTES = 512 << 20
MAX_RUNS = 512
SECOND_NS = 1_000_000_000
CONTEXT_FIELDS = ("frame", "heap_usage", "heap_target")


@dataclass(frozen=True)
class Candidate:
    block: int
    chunk: int
    age: int
    device: bool
    host: bool


@dataclass(frozen=True)
class Chunk:
    live: int
    local: bool


@dataclass(frozen=True)
class Decision:
    mirror: int
    decision: int
    t_ns: int
    over: int
    slots: int
    block_bytes: int
    candidates: list[Candidate]
    chunks: list[Chunk]
    chosen: list[int]
    context: dict[str, int]


def unsigned(value, field, minimum=0, maximum=(1 << 64) - 1):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {field}")
    return value


def boolean(value, field):
    if type(value) is not bool:
        raise ValueError(f"invalid {field}")
    return value


def array(value, field, length=None):
    if not isinstance(value, list) or (length is not None and len(value) != length):
        raise ValueError(f"invalid {field}")
    return value


def unique_keys(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON field")
    return record


def parse_decision(record, mirror):
    slots = unsigned(record["slots"], "slots", 1, NO_CHUNK)
    block_bytes = unsigned(record["block_bytes"], "block_bytes", 1)
    unsigned(slots * block_bytes, "chunk byte size")
    chunks = []
    for row in array(record["chunks"], "chunks"):
        live, local = array(row, "chunk", 2)
        chunks.append(Chunk(unsigned(live, "chunk occupancy", maximum=slots), boolean(local, "chunk locality")))

    candidates = []
    for row in array(record["candidates"], "candidates"):
        block, chunk, age, device, host = array(row, "candidate", 5)
        chunk = unsigned(chunk, "candidate chunk", maximum=NO_CHUNK)
        if chunk != NO_CHUNK and chunk >= len(chunks):
            raise ValueError("candidate names an unknown chunk")
        candidates.append(Candidate(unsigned(block, "candidate block"), chunk,
                                    unsigned(age, "candidate age", maximum=NO_CHUNK),
                                    boolean(device, "device-address state"), boolean(host, "host state")))
    blocks = {candidate.block for candidate in candidates}
    if len(blocks) != len(candidates):
        raise ValueError("duplicate candidate block")
    occupancy = Counter(candidate.chunk for candidate in candidates if candidate.chunk != NO_CHUNK)
    if any(count > chunks[chunk].live for chunk, count in occupancy.items()):
        raise ValueError("candidate count exceeds chunk occupancy")

    chosen = [unsigned(block, "chosen block") for block in array(record["chosen"], "chosen")]
    if chosen != sorted(set(chosen)) or not blocks.issuperset(chosen):
        raise ValueError("chosen blocks must be sorted, unique candidates")
    context = {field: unsigned(record[field], field) for field in CONTEXT_FIELDS if field in record}
    if context and len(context) != len(CONTEXT_FIELDS):
        raise ValueError("pressure context requires frame, heap_usage, and heap_target")
    return Decision(mirror, unsigned(record["decision"], "decision", 1),
                    unsigned(record["t_ns"], "t_ns"), unsigned(record["over"], "over"), slots,
                    block_bytes, candidates, chunks, chosen, context)


def parse_runs(value, block_count):
    rows = array(value, "binder runs")
    if len(rows) > MAX_RUNS:
        raise ValueError("too many binder runs")
    runs = []
    for row in rows:
        first, count = array(row, "binder run", 2)
        first = unsigned(first, "first block")
        count = unsigned(count, "run count", 1)
        unsigned(first + count - 1, "last block")
        runs.append([first, count])
    runs.sort()
    if any(left + count > right for (left, count), (right, _) in zip(runs, runs[1:])):
        raise ValueError("overlapping binder runs")
    if sum(count for _, count in runs) != block_count:
        raise ValueError("binder runs do not match block_count")
    return runs


def load_decisions(lines):
    decisions = []
    limits = []
    observed = []
    last = {}
    for number, line in enumerate(lines, 1):
        _, marker, payload = line.partition(PREFIX)
        if not marker:
            continue
        try:
            record = json.loads(payload, object_pairs_hook=unique_keys)
            if not isinstance(record, dict) or type(record.get("version")) is not int or record["version"] != 1:
                raise ValueError("expected version 1 residency record")
            mirror = unsigned(record["mirror"], "mirror")
            record_type = record["type"]
            if record_type == "limit":
                reason = record["reason"]
                if reason not in ("decisions", "candidates", "chunks", "bytes", "allocation", "binder_events"):
                    raise ValueError("invalid capture limit reason")
                limits.append({"mirror": mirror, "reason": reason})
                continue
            if record_type in ("bind", "unbind"):
                event = {"type": record_type, "mirror": mirror, "t_ns": unsigned(record["t_ns"], "t_ns"),
                         "block_count": unsigned(record["block_count"], "block count")}
                fields = ("duration_ns",) if record_type == "bind" else ("local_freed_bytes", "host_freed_bytes")
                event.update((field, unsigned(record[field], field)) for field in fields)
                if "runs" in record:
                    event["runs"] = parse_runs(record["runs"], event["block_count"])
                observed.append(event)
                continue
            if record_type != "decision":
                raise ValueError(f"unknown residency record type {record_type!r}")
            decision = parse_decision(record, mirror)
            prior = last.get(mirror)
            if prior and (decision.decision <= prior.decision or decision.t_ns < prior.t_ns):
                raise ValueError("decisions for a mirror are out of order")
            last[mirror] = decision
            decisions.append(decision)
        except (KeyError, ValueError) as error:
            raise ValueError(f"line {number}: malformed residency record ({error})") from error
    if not decisions:
        raise ValueError("no complete residency decisions found")
    return decisions, limits, observed


def by_chunk(candidates):
    chunks = defaultdict(list)
    for candidate in candidates:
        if candidate.chunk != NO_CHUNK:
            chunks[candidate.chunk].append(candidate)
    return chunks


def reclaim_host(decision, candidates):
    grouped = by_chunk(candidates)
    whole = [chunk for chunk, blocks in grouped.items()
             if not decision.chunks[chunk].local and len(blocks) == decision.chunks[chunk].live
             and not any(block.device for block in blocks)]
    whole.sort(key=lambda chunk: (max(block.age for block in grouped[chunk]), chunk))
    picked = []
    for chunk in whole:
        blocks = grouped[chunk]
        if (len(picked) + len(blocks)) * decision.block_bytes <= MAX_BYTES:
            picked.extend(block.block for block in blocks)
    return picked


def reorder_sampled_chunks(whole, grouped, scores):
    positions = defaultdict(list)
    for index, chunk in enumerate(whole):
        blocks = grouped[chunk]
        if all(block.block in scores for block in blocks):
            positions[any(block.device for block in blocks)].append(index)
    for indices in positions.values():
        ordered = sorted((whole[index] for index in indices),
                         key=lambda chunk: sum(scores[block.block] for block in grouped[chunk]))
        for index, chunk in zip(indices, ordered):
            whole[index] = chunk


def choose_local(decision, candidates, recency_first, scores):
    grouped = by_chunk(candidates)
    live = [chunk.live if chunk.local else 0 for chunk in decision.chunks]

    def whole_order(chunk):
        device = any(block.device for block in grouped[chunk])
        newest = max(block.age for block in grouped[chunk])
        priority = (newest, live[chunk]) if recency_first else (live[chunk], newest)
        return (device, *priority, chunk)

    whole = sorted((chunk for chunk, blocks in grouped.items() if len(blocks) == live[chunk]), key=whole_order)
    if scores:
        reorder_sampled_chunks(whole, grouped, scores)
    chunk_bytes = decision.slots * decision.block_bytes
    spare = sum(decision.slots - count for count in live if count) * decision.block_bytes
    reclaimed = 0
    picked = []
    taken = set()
    for chunk in whole:
        if reclaimed >= decision.over:
            break
        if (len(picked) + live[chunk]) * decision.block_bytes > MAX_BYTES:
            continue
        taken.add(chunk)
        reclaimed += chunk_bytes
        spare -= min(spare, chunk_bytes - live[chunk] * decision.block_bytes)
        picked.extend(block.block for block in grouped[chunk])

    def partial_order(candidate):
        left = (decision.slots if candidate.chunk == NO_CHUNK else
                live[candidate.chunk] - len(grouped[candidate.chunk]))
        return (candidate.device, left, candidate.age, candidate.block)

    if reclaimed < decision.over:
        partial = min(max(0, decision.over - reclaimed - spare), MAX_BYTES - len(picked) * decision.block_bytes)
        count = (partial + decision.block_bytes - 1) // decision.block_bytes
        remaining = sorted((candidate for candidate in candidates if candidate.chunk not in taken), key=partial_order)
        picked.extend(candidate.block for candidate in remaining[:count])
    return picked


def pick(decision, recency_first=False, scores=None):
    candidates = [candidate for candidate in decision.candidates if decision.over or candidate.host]
    chosen = reclaim_host(decision, candidates)
    if decision.over:
        local = [candidate for candidate in candidates
                 if candidate.chunk == NO_CHUNK or decision.chunks[candidate.chunk].local]
        chosen.extend(choose_local(decision, local, recency_first, scores))
    return sorted(chosen)


def metrics(decision, chosen):
    selected = set(chosen)
    grouped = by_chunk(candidate for candidate in decision.candidates if candidate.block in selected)
    local_chunks = sum(decision.chunks[chunk].local and len(blocks) == decision.chunks[chunk].live
                       for chunk, blocks in grouped.items())
    host_chunks = sum(not decision.chunks[chunk].local and len(blocks) == decision.chunks[chunk].live
                      for chunk, blocks in grouped.items())
    chunk_bytes = decision.slots * decision.block_bytes
    return {"blocks": chosen, "selected_block_bytes": len(chosen) * decision.block_bytes,
            "whole_local_chunk_bytes": local_chunks * chunk_bytes,
            "whole_host_chunk_bytes": host_chunks * chunk_bytes}


class RebindHistory:
    def __init__(self, blocks, events):
        self.blocks = sorted(blocks)
        self.events = sorted(events, key=lambda event: event["t_ns"])
        self.next_event = 0
        self.pending = {}
        self.scores = {}
        self.pairs = 0
        self.range_gaps = 0
        self.total_delay_ns = 0
        self.max_delay_ns = 0
        self.total_apportioned_binder_ns = 0

    def advance(self, before_ns):
        while self.next_event < len(self.events):
            event = self.events[self.next_event]
            if before_ns is not None and event["t_ns"] >= before_ns:
                break
            self.next_event += 1
            if "runs" not in event:
                self.pending.clear()
                self.range_gaps += 1
                continue
            now = event["t_ns"]
            for first, count in event["runs"]:
                begin = bisect_left(self.blocks, first)
                end = bisect_left(self.blocks, first + count, lo=begin)
                if event["type"] == "unbind":
                    for index in range(begin, end):
                        self.pending[self.blocks[index]] = now
                    continue
                apportioned = event["duration_ns"] // event["block_count"]
                for index in range(begin, end):
                    block = self.blocks[index]
                    prior = self.pending.pop(block, None)
                    if prior is None or prior >= now:
                        continue
                    delay = now - prior
                    self.scores[block] = apportioned * SECOND_NS // (SECOND_NS + delay)
                    self.pairs += 1
                    self.total_delay_ns += delay
                    self.max_delay_ns = max(self.max_delay_ns, delay)
                    self.total_apportioned_binder_ns += apportioned

    def summary(self):
        return {"tracked_address_blocks": len(self.blocks), "observed_pairs": self.pairs,
                "range_gaps": self.range_gaps, "total_rebind_delay_ns": self.total_delay_ns,
                "max_rebind_delay_ns": self.max_delay_ns,
                "estimated_apportioned_binder_ns": self.total_apportioned_binder_ns}


def replay(lines):
    decisions, limits, observed = load_decisions(lines)
    blocks = defaultdict(set)
    events = defaultdict(list)
    for decision in decisions:
        blocks[decision.mirror].update(candidate.block for candidate in decision.candidates)
    for event in observed:
        events[event["mirror"]].append(event)
    histories = {mirror: RebindHistory(blocks[mirror], events[mirror]) for mirror in sorted(blocks.keys() | events.keys())}
    snapshots = []
    for decision in decisions:
        baseline = pick(decision)
        if baseline != decision.chosen:
            raise ValueError(f"mirror {decision.mirror} decision {decision.decision}: "
                             "replayed picker disagrees with recorded victims")
        alternative = pick(decision, recency_first=True)
        history = histories[decision.mirror]
        history.advance(decision.t_ns)
        adaptive = pick(decision, scores=history.scores)
        snapshots.append({"mirror": decision.mirror, "decision": decision.decision, "t_ns": decision.t_ns,
                          "over": decision.over, "current": metrics(decision, baseline),
                          "recency_first": metrics(decision, alternative), "adaptive": metrics(decision, adaptive),
                          "adaptive_sampled_blocks": sum(candidate.block in history.scores
                                                         for candidate in decision.candidates), **decision.context})
    rebinds = []
    for mirror, history in histories.items():
        history.advance(None)
        rebinds.append({"mirror": mirror, **history.summary()})
    return {"mode": "independent_decision_snapshots", "limits": limits, "observed_events": observed,
            "observed_rebinds": rebinds, "snapshots": snapshots}


def main(argv=None):
    parser = argparse.ArgumentParser(description=(
        "Verify recorded Kyty sparse mirror eviction decisions and compare recency-first and adaptive rankings. "
        "Each comparison starts from the recorded snapshot at the same pressure and eviction cap. "
        "Adaptive ranking prefers lower total estimated cost among fully sampled whole chunks in each device class. "
        "Each block uses the last completed address rebind before the decision, with the batch binder duration "
        "divided by the batch block count and discounted by 1 second / (1 second + rebind delay). "
        "Untrained chunks keep their original positions. Run gaps clear pending rebind matches. "
        "Rebind summaries cover addresses present in candidate snapshots. Whole-chunk bytes are inferred "
        "from selected victims and occupancy. Neither result estimates a GPU stall or end-to-end savings."))
    parser.add_argument("trace", type=Path, help="stderr or verbose CTest log containing residency trace records")
    parser.add_argument("--json", action="store_true", help="include per-decision results and observed binder events as JSON")
    args = parser.parse_args(argv)
    try:
        with args.trace.open("rb") as data:
            encoding = "utf-16" if data.peek(2)[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
            with io.TextIOWrapper(data, encoding=encoding) as trace:
                result = replay(trace)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"Verified {len(result['snapshots'])} independent decisions, with {len(result['limits'])} trace limit records.")
    for row in result["snapshots"]:
        current, alternate, adaptive = row["current"], row["recency_first"], row["adaptive"]
        pressure = (f" frame {row['frame']} heap usage {row['heap_usage']} bytes, target {row['heap_target']} bytes"
                    if "frame" in row else "")
        print(f"mirror {row['mirror']} decision {row['decision']}{pressure}: whole local bytes "
              f"{current['whole_local_chunk_bytes']} / {alternate['whole_local_chunk_bytes']} / "
              f"{adaptive['whole_local_chunk_bytes']}, selected block bytes {current['selected_block_bytes']} / "
              f"{alternate['selected_block_bytes']} / {adaptive['selected_block_bytes']} "
              f"(current / recency-first / adaptive, {row['adaptive_sampled_blocks']} sampled candidate blocks)")
    print(f"Observed {len(result['observed_events'])} binder events. Use --json for individual events.")
    for row in result["observed_rebinds"]:
        print(f"mirror {row['mirror']}: {row['observed_pairs']} observed rebind pairs among "
              f"{row['tracked_address_blocks']} tracked candidate addresses, {row['range_gaps']} range gaps, "
              f"total between-event delay {row['total_rebind_delay_ns']} ns, "
              f"estimated apportioned binder duration {row['estimated_apportioned_binder_ns']} ns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
