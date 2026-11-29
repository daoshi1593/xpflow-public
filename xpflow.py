"""Persistent NVIDIA GPU scheduler for trusted local users."""
import argparse
from contextlib import ExitStack, contextmanager
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

BASE = Path(os.environ.get("XPFLOW_HOME", Path.home() / ".local/share/xpflow")).expanduser().resolve()
AUTO_PRIORITIES = {"train": 40, "train_retry": 30, "watch_eval": 20,
                   "checkpoint_eval": 20, "eval": 10}
DEFAULTS = {
    "admit_util": 30, "admit_memory": 60, "admit_seconds": 10, "poll_seconds": 3,
    "stop_util": 78, "stop_memory": 80, "guard_seconds": 2, "observe_seconds": 60,
    "max_retries": 3, "max_evaluations": 8, "eval_gpus": [], "eval_fallback": True,
    "pause_evaluations": False, "min_free_bytes": 0, "checkpoint_watches": [], "series_rankings": {}, "auto_priorities": AUTO_PRIORITIES, "aging_seconds": 0,
}
DEFAULT_RANKING = {
    "sort": [["strict_success", "max"], ["mean_error", "min"]],
    "retain_best_by": [["mean_error", "min"], ["strict_success", "max"]],
}
ACTIVE = {"observing", "running", "postprocessing"}
TERMINAL = {"complete", "failed", "cancelled", "blocked"}


def put(path, value):
    temp = path.with_name(f".{path.name}.{uuid4().hex}.pending")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(value + "\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    put(path, json.dumps(value, ensure_ascii=False, allow_nan=False))


def settings(q):
    path = q / "config.json"
    raw = load(path) if path.exists() else {}
    if not isinstance(raw, dict) or raw.keys() - DEFAULTS.keys():
        raise ValueError("config.json must contain only documented settings")
    cfg = {**DEFAULTS, **raw}
    for key in ("admit_util", "admit_memory", "stop_util", "stop_memory"):
        validate_limit(key, cfg[key])
    if ((cfg["stop_util"] is not None and cfg["admit_util"] > cfg["stop_util"])
            or cfg["admit_memory"] > cfg["stop_memory"]):
        raise ValueError("Admission thresholds must not exceed runtime thresholds")
    for key in ("poll_seconds", "guard_seconds", "max_evaluations"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("admit_seconds", "observe_seconds", "max_retries", "min_free_bytes", "aging_seconds"):
        if type(cfg[key]) is not int or cfg[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("eval_fallback", "pause_evaluations"):
        if type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if not isinstance(cfg["eval_gpus"], list) or any(type(g) is not int or g < 0 for g in cfg["eval_gpus"]):
        raise ValueError("eval_gpus must be a list of nonnegative GPU indices")
    if not isinstance(cfg["checkpoint_watches"], list):
        raise ValueError("checkpoint_watches must be a list")
    for watch in cfg["checkpoint_watches"]:
        validate_watch(watch)
    priorities = cfg["auto_priorities"]
    if not isinstance(priorities, dict) or priorities.keys() - AUTO_PRIORITIES.keys():
        raise ValueError("auto_priorities must contain only documented job classes")
    cfg["auto_priorities"] = {**AUTO_PRIORITIES, **{key: validate_priority(value)
                                                   for key, value in priorities.items()}}
    rankings = cfg["series_rankings"]
    if not isinstance(rankings, dict) or any(not name.strip() for name in rankings):
        raise ValueError("series_rankings must map nonempty series names to ranking rules")
    for rule in rankings.values():
        validate_ranking(rule)
    return cfg


def validate_limit(key, value):
    if key == "stop_util" and value is None:
        return None
    if type(value) is not int or not 1 <= value <= 100:
        raise ValueError(f"{key} must be 1–100" + (" or null" if key == "stop_util" else ""))
    return value


def validate_ranking(rule):
    if not isinstance(rule, dict) or "sort" not in rule or rule.keys() - {"sort", "retain_best_by"}:
        raise ValueError("Each ranking requires sort and may specify retain_best_by")
    for field, order in rule.items():
        if not isinstance(order, list) or not order:
            raise ValueError(f"{field} must be a nonempty array of [metric, min|max] pairs")
        seen = set()
        for pair in order:
            if (not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str)
                    or not pair[0].strip() or pair[0] in seen or pair[1] not in ("min", "max")):
                raise ValueError(f"{field} requires unique, nonempty metrics with min or max direction")
            seen.add(pair[0])


def validate_priority(value):
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError("Priority must be an integer from 0 to 100")
    return value


def priority_argument(value):
    try:
        return None if value == "auto" else validate_priority(int(value))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use a priority from 0 to 100 or auto") from error


def validate_watch(watch):
    required = {"name", "cwd", "glob", "argv"}
    optional = {"after_gpu", "series", "retain_series_best", "quality_gate", "stop_util", "stop_memory", "priority"}
    if not isinstance(watch, dict) or not required <= watch.keys() or watch.keys() - required - optional:
        raise ValueError("Each watch needs name, cwd, glob and argv, with optional after_gpu")
    if any(not isinstance(watch[k], str) or not watch[k] for k in ("name", "cwd", "glob")):
        raise ValueError("Watch name, cwd and glob must be nonempty strings")
    if not Path(watch["cwd"]).is_absolute() or Path(watch["glob"]).is_absolute() or ".." in Path(watch["glob"]).parts:
        raise ValueError("Watch cwd must be absolute and glob confined to cwd")
    validate_argv(watch["argv"])
    if not any("{checkpoint}" in arg for arg in watch["argv"]):
        raise ValueError("Watch argv must reference {checkpoint}")
    if "after_gpu" in watch:
        validate_argv(watch["after_gpu"])
    if "series" in watch and (not isinstance(watch["series"], str) or not watch["series"]):
        raise ValueError("Watch series must be a nonempty string")
    if "retain_series_best" in watch and type(watch["retain_series_best"]) is not bool:
        raise ValueError("Watch retain_series_best must be a boolean")
    if watch.get("retain_series_best") and not watch.get("series"):
        raise ValueError("Watch retention requires a series")
    if "quality_gate" in watch:
        validate_gate(watch["quality_gate"])
    for key in ("stop_util", "stop_memory"):
        if key in watch:
            validate_limit(key, watch[key])
    if "priority" in watch:
        validate_priority(watch["priority"])


def validate_argv(value):
    if not isinstance(value, list) or not value or not value[0] or any(not isinstance(x, str) for x in value):
        raise ValueError("A command must be a nonempty JSON array of strings")
    return value


def queue_root():
    BASE.mkdir(parents=True, exist_ok=True, mode=0o700)
    return BASE


def requests(q):
    return list(q.glob("xpflow/*/xpflow.json"))


def enqueue(attempt, name, kind, args, cwd, **options):
    request = dict(name=name, kind=kind, args=list(args), cwd=str(cwd),
                   submitted_ns=time.time_ns(), **options)
    save(attempt / "xpflow.json", request)


@contextmanager
def exclusive(path):
    import fcntl
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield stream


def gpu_lock_path(q, gpu):
    return q / f"gpu-{gpu}.lock"


def queue_control(attempt):
    path = attempt / "queue-control.json"
    return load(path) if path.is_file() else {}


def job_class(request):
    if request["kind"] == "train":
        return "train_retry" if request.get("retry_of") else "train"
    if request.get("checkpoint"):
        return "watch_eval" if request.get("source") == "watch" else "checkpoint_eval"
    return "eval"


def priority_details(request, control, cfg, now_ns):
    category = job_class(request)
    explicit = control.get("priority", request.get("priority"))
    age_ns = max(0, now_ns - request["submitted_ns"])
    base = cfg["auto_priorities"][category] if explicit is None else explicit
    aging = cfg["aging_seconds"] if explicit is None else 0
    bonus = age_ns // (aging * 1_000_000_000) if aging else 0
    return {"class": category, "priority_mode": "auto" if explicit is None else "manual",
            "base_priority": base, "effective_priority": min(100, base + bonus),
            "held": control.get("held", False), "queued_seconds": age_ns // 1_000_000_000}


def request_order(request, control=None, cfg=DEFAULTS, now_ns=None):
    details = priority_details(request, control or {}, cfg, time.time_ns() if now_ns is None else now_ns)
    submitted = request["submitted_ns"]
    priority = details["effective_priority"]
    checkpoint = request.get("checkpoint") if request["kind"] == "eval" else None
    if checkpoint and not (cfg["aging_seconds"] and priority == 100):
        try:
            return -priority, 0, -Path(checkpoint).stat().st_mtime_ns, submitted
        except OSError:
            pass
    return -priority, 1, submitted, submitted


def update_queue_entry(q, attempt, changes, cfg):
    with exclusive(q / "queue-policy.lock") as queue_lock:
        if queue_lock is None:
            raise ValueError("Scheduler is selecting jobs. Retry the queue update.")
        with exclusive(attempt / "running.lock") as attempt_lock:
            if attempt_lock is None or state(attempt, cfg) != "queued" or (attempt / "cancel").exists():
                raise ValueError("Queue updates require a queued attempt that has not started or been cancelled")
            existing = queue_control(attempt)
            updated = {**existing, **changes}
            if updated != existing:
                updated["revision"] = uuid4().hex
                save(attempt / "queue-control.json", updated)
                (attempt / "waiting").unlink(missing_ok=True)


def queue_entries(q, cfg, *, include_history=False):
    now = time.time_ns()
    rows = []
    for file in requests(q):
        attempt = file.parent
        status = state(attempt, cfg)
        if status != "queued" and not include_history:
            continue
        request = load(file)
        control = queue_control(attempt)
        details = priority_details(request, control, cfg, now)
        row = {"attempt": str(attempt), "name": request["name"], "kind": request["kind"],
               "source": request.get("source", "legacy"), "state": status}
        if status == "queued":
            row.update(details)
            row["reason"] = wait_reason(attempt, details["held"])
            group = int(details["held"] or row["reason"] == "cancellation_requested")
        else:
            group = 2
        key = (group, *request_order(request, control, cfg, now), str(attempt))
        rows.append((key, row))
    position = 0
    for key, row in sorted(rows, key=lambda entry: entry[0]):
        if key[0] == 0:
            position += 1
            row["position"] = position
        yield row


def gpu_samples(gpu=None):
    argv = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits"]
    if gpu is not None:
        argv.extend(["-i", str(gpu)])
    raw = subprocess.check_output(argv, text=True, timeout=5)
    return [tuple(map(int, line.split(","))) for line in raw.splitlines()]


def idle(cfg=DEFAULTS):
    return {gpu for gpu, util, used, total in gpu_samples()
            if 0 <= util < cfg["admit_util"] and used >= 0 and total > 0
            and used * 100 < cfg["admit_memory"] * total}


def state(attempt, cfg=DEFAULTS):
    if (attempt / "exit").is_file():
        if (attempt / "terminal").is_file():
            return (attempt / "terminal").read_text().strip()
        return "complete" if int((attempt / "exit").read_text()) == 0 else "failed"
    if (attempt / "gpu.released").is_file():
        return "postprocessing"
    started = attempt / "xpflow.started"
    if not started.is_file():
        return "queued"
    return "observing" if time.time() - float(started.read_text()) < cfg["observe_seconds"] else "running"


def finish(attempt, code, reason=None, terminal=None):
    if reason:
        put(attempt / "failure", reason)
    if terminal:
        put(attempt / "terminal", terminal)
    put(attempt / "exit", str(code if code >= 0 else 128 - code))


def process_identity(pid):
    try:
        # /proc/[pid]/stat fields after the final ")" start with process state.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return {"pid": pid, "start": fields[19], "boot": boot}
    except (OSError, ValueError, IndexError):
        return None


def verified_process(identity):
    return bool(identity and process_identity(identity["pid"]) == identity)


def terminate_group(pid, identity):
    if not verified_process(identity):
        return
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(3)
    current = process_identity(pid)
    if current is not None and current != identity:
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def stop_started_process(process, identity):
    """Stop and reap a child started by this worker."""
    if identity:
        terminate_group(process.pid, identity)
    if process.poll() is None:
        # This Popen owns the unreaped child even if procfs is unavailable.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait()


def run_phase(argv, cwd, env, log, locks, attempt, cfg, gpu):
    if (attempt / "cancel").exists():
        return 130, "cancelled_by_user"
    process = subprocess.Popen([arg.replace("{attempt}", str(attempt)) for arg in argv], cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
                               start_new_session=True, pass_fds=tuple(lock.fileno() for lock in locks))
    identity = None
    try:
        identity = process_identity(process.pid)
        if identity:
            save(attempt / "process.json", identity)
        while process.poll() is None:
            if (attempt / "cancel").exists():
                stop_started_process(process, identity)
                return 130, "cancelled_by_user"
            if gpu is not None:
                try:
                    _, util, used, total = gpu_samples(gpu)[0]
                    if not 0 <= util <= 100 or not 0 <= used <= total or total <= 0:
                        raise ValueError("Invalid GPU sample")
                    stop_util = cfg["stop_util"]
                    red_line = ((stop_util is not None and util >= stop_util)
                                or used * 100 >= total * cfg["stop_memory"])
                    reason = "gpu_red_line" if red_line else None
                except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                    reason = "gpu_query_failed"
                if reason:
                    if process.poll() is not None:
                        break
                    stop_started_process(process, identity)
                    return 3, reason
            try:
                process.wait(timeout=cfg["guard_seconds"])
            except subprocess.TimeoutExpired:
                pass
        return process.returncode, None
    except BaseException:
        stop_started_process(process, identity)
        raise
    finally:
        if process.poll() is not None:
            (attempt / "process.json").unlink(missing_ok=True)


def run_command(request, gpu, log, lock, gpu_lock, release_gpu, attempt, cfg):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(gpu),
               XPFLOW_GPU=str(gpu), XPFLOW_ATTEMPT=str(attempt), XPFLOW_PHASE="gpu")
    limits = {key: validate_limit(key, request[key]) for key in ("stop_util", "stop_memory") if key in request}
    code, reason = run_phase(request["args"], request["cwd"], env, log, (lock, gpu_lock), attempt,
                             {**cfg, **limits}, gpu)
    if code == 0 and request.get("after_gpu"):
        release_gpu()
        put(attempt / "gpu.released", str(time.time()))
        env.update(CUDA_VISIBLE_DEVICES="", XPFLOW_PHASE="cpu")
        return run_phase(request["after_gpu"], request["cwd"], env, log, (lock,), attempt, cfg, None)
    return code, reason


def worker(attempt, gpu, revision=None):
    q = attempt.parent.parent
    cfg = settings(q)
    with exclusive(attempt / "running.lock") as lock, ExitStack() as gpu_locks:
        if lock is None or state(attempt, cfg) != "queued" or (attempt / "cancel").exists():
            return
        control = queue_control(attempt)
        if control.get("held") or (revision is not None and revision != control.get("revision", "")):
            return
        request = load(attempt / "xpflow.json")
        gpu_lock = gpu_locks.enter_context(exclusive(gpu_lock_path(q, gpu)))
        if gpu_lock is None:
            return
        try:
            if gpu not in idle(cfg):
                return
        except (OSError, subprocess.SubprocessError, ValueError):
            return
        put(attempt / "gpu", str(gpu))
        put(attempt / "pid", str(os.getpid()))
        save(attempt / "worker.json", process_identity(os.getpid()))
        put(attempt / "xpflow.started", str(time.time()))
        with (attempt / f"{request['kind']}.log").open("ab", buffering=0) as log:
            try:
                checkpoint = request.get("checkpoint_sha256")
                if checkpoint and not checkpoint_matches(request):
                    finish(attempt, 1, "checkpoint_changed", "blocked")
                    return
                code, reason = run_command(request, gpu, log, lock, gpu_lock, gpu_locks.close, attempt, cfg)
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                log.write(f"{error}\n".encode())
                code, reason = 1, "launch_error"
        terminal = "cancelled" if reason == "cancelled_by_user" else None
        if code == 0 and request.get("quality_gate"):
            if not passes_gate(read_report(attempt), request["quality_gate"]):
                code, reason, terminal = 1, "quality_gate_failed", "blocked"
        finish(attempt, code, reason or (f"exit_{code}" if code else None), terminal)


def read_report(attempt):
    try:
        report = load(attempt / "report.json")
        return report if isinstance(report, dict) else {}
    except (OSError, ValueError):
        return {}


def finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def validate_gate(gate):
    if not isinstance(gate, dict) or not gate:
        raise ValueError("A quality gate must be a nonempty JSON object")
    for bounds in gate.values():
        if (not isinstance(bounds, dict) or not bounds or bounds.keys() - {"min", "max"}
                or not all(finite(x) for x in bounds.values())
                or bounds.get("min", -math.inf) > bounds.get("max", math.inf)):
            raise ValueError("Quality gate bounds require finite min and/or max")
    return gate


def passes_gate(report, gate):
    for metric, bounds in gate.items():
        value = report.get(metric)
        if not finite(value) or not bounds.get("min", -math.inf) <= value <= bounds.get("max", math.inf):
            return False
    return True


def metric_order(row, order):
    metrics = row["metrics"]
    return tuple(metrics[key] if direction == "min" else -metrics[key] for key, direction in order)


def ranked(q, rankings=None):
    rankings = settings(q)["series_rankings"] if rankings is None else rankings
    rows = []
    for file in requests(q):
        attempt = file.parent
        status = state(attempt)
        if status != "complete" and not (status == "blocked" and (attempt / "failure").is_file()
                                         and (attempt / "failure").read_text().strip() == "quality_gate_failed"):
            continue
        request = load(file)
        if request["kind"] != "eval" or not request.get("series"):
            continue
        series = request["series"]
        report = read_report(attempt)
        order = rankings.get(series, DEFAULT_RANKING)["sort"]
        if not all(finite(report.get(key)) for key, _ in order):
            continue
        if series not in rankings and any(report[key] < 0 for key, _ in order):
            continue
        row = dict(attempt=str(attempt), series=series, name=request["name"],
                   metrics={key: value for key, value in report.items() if finite(value)},
                   retain_series_best=request.get("retain_series_best", False), state=status)
        for key, _ in DEFAULT_RANKING["sort"]:
            if key in row["metrics"]:
                row[key] = row["metrics"][key]
        rows.append(row)
    def ranking_key(row):
        series = row["series"]
        return (series in rankings, series if series in rankings else "",
                metric_order(row, rankings.get(series, DEFAULT_RANKING)["sort"]), row["attempt"])
    return sorted(rows, key=ranking_key)


def retain_artifacts(rows, rankings=None):
    rankings = rankings or {}
    groups = {}
    for row in rows:
        groups.setdefault(row["series"], []).append(row)
    for series, group in groups.items():
        order = rankings.get(series, DEFAULT_RANKING).get("retain_best_by")
        alternate = None
        if order:
            candidates = (row for row in group if all(key in row["metrics"] for key, _ in order))
            alternate = min(candidates, key=lambda row: (metric_order(row, order), row["attempt"]), default=None)
        for row in group:
            if row is alternate or row is group[0] or not row["retain_series_best"]:
                continue
            attempt = Path(row["attempt"])
            raw = attempt / "artifacts"
            if not raw.is_dir() or raw.is_symlink() or raw.resolve() != raw:
                continue
            with exclusive(attempt / "retention.lock") as lock:
                if lock is None:
                    continue
                if not (attempt / "rebuild.json").exists():
                    save(attempt / "rebuild.json", {"request": load(attempt / "xpflow.json"),
                         "report": read_report(attempt),
                         "entries": sorted(str(p.relative_to(raw)) for p in raw.rglob("*"))})
                shutil.rmtree(raw)


def retry_attempt(attempt, request, *, manual=False):
    path = attempt.with_name(uuid5(NAMESPACE_URL, f"xpflow:{attempt.name}:retry").hex)
    path.mkdir(exist_ok=True, mode=0o700)
    with exclusive(path / "enqueue.lock") as lock:
        if lock is None:
            return path
        if not (path / "xpflow.json").exists():
            new = {**request, "retry_of": str(attempt),
                   "retry_count": 0 if manual else request.get("retry_count", 0) + 1,
                   "submitted_ns": time.time_ns()}
            priority = queue_control(attempt).get("priority", request.get("priority"))
            if priority is None:
                new.pop("priority", None)
            else:
                new["priority"] = priority
            save(path / "xpflow.json", new)
    return path


def dependency_state(request):
    for parent in map(Path, request.get("depends_on", [])):
        status = state(parent)
        if status in TERMINAL - {"complete"}:
            return "blocked"
        if status != "complete":
            return "waiting"
    return "ready"


def reconcile(attempt):
    worker_file = attempt / "worker.json"
    if worker_file.is_file() and not verified_process(load(worker_file)):
        child_file = attempt / "process.json"
        if child_file.is_file():
            child = load(child_file)
            if verified_process(child):
                terminate_group(child["pid"], child)
    with exclusive(attempt / "running.lock") as lock:
        if lock is not None and state(attempt) in ACTIVE:
            cancelled = (attempt / "cancel").exists()
            finish(attempt, 130 if cancelled else 1, "cancelled_by_user" if cancelled else "worker_lost",
                   "cancelled" if cancelled else None)


def dispatch(q, free, children, env, can_start, on_start, cfg=DEFAULTS, *, on_wait=None):
    def waiting(attempt, reason):
        if on_wait is not None:
            on_wait(attempt, reason)

    evaluation_count = 0
    queued = []
    for file in requests(q):
        attempt = file.parent
        request = load(file)
        status = state(attempt, cfg)
        if status in ACTIVE:
            reconcile(attempt)
            status = state(attempt, cfg)
        if status in ACTIVE or (status == "queued" and attempt in children):
            if status == "queued":
                waiting(attempt, "worker_starting")
            if status != "postprocessing":
                gpu = attempt / "gpu"
                if gpu.is_file():
                    free.discard(int(gpu.read_text()))
                elif attempt in children:
                    free.discard(children[attempt][1])
            evaluation_count += request["kind"] == "eval"
            continue
        if status == "failed" and request.get("retry_count", 0) < request.get("max_retries", cfg["max_retries"]):
            retry_attempt(attempt, request)
        if status != "queued":
            continue
        with exclusive(attempt / "running.lock") as lock:
            if lock is None:
                waiting(attempt, "worker_lock_held")
                gpu = attempt / "gpu"
                if gpu.is_file():
                    free.discard(int(gpu.read_text()))
                else:
                    free.clear()
                evaluation_count += request["kind"] == "eval"
                continue
            if (attempt / "cancel").exists():
                finish(attempt, 130, "cancelled_by_user", "cancelled")
                continue
            dependency = dependency_state(request)
            if dependency == "blocked":
                finish(attempt, 1, "dependency_failed", "blocked")
            else:
                control = queue_control(attempt)
                if control.get("held"):
                    waiting(attempt, "held")
                elif dependency == "ready":
                    queued.append((attempt, request, control))
                else:
                    waiting(attempt, "dependency_pending")
    for gpu in tuple(free):
        with exclusive(gpu_lock_path(q, gpu)) as lock:
            if lock is None:
                free.discard(gpu)
    eval_gpus = set(cfg["eval_gpus"])
    now_ns = time.time_ns()
    for attempt, request, control in sorted(
            queued, key=lambda job: (*request_order(job[1], job[2], cfg, now_ns), str(job[0]))):
        is_eval = request["kind"] == "eval"
        if is_eval and evaluation_count >= cfg["max_evaluations"]:
            waiting(attempt, "evaluation_limit")
            continue
        admission = can_start(attempt, request)
        if admission is not True:
            waiting(attempt, admission or "admission_paused")
            continue
        if is_eval:
            eligible = free & eval_gpus
            if not eligible and (cfg["eval_fallback"] or not eval_gpus):
                eligible = free
        else:
            eligible = free - eval_gpus
        if not eligible:
            waiting(attempt, "no_gpu_ready_in_pool")
            continue
        gpu = min(eligible)
        free.remove(gpu)
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker",
                                  str(attempt), str(gpu), control.get("revision", "")],
                                 env=env, start_new_session=True)
        children[attempt] = (child, gpu)
        waiting(attempt, "worker_starting")
        evaluation_count += is_eval
        on_start(request, gpu)


@lru_cache(maxsize=4096)
def checkpoint_digest(path, inode, size, modified_ns):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hash_stream(stream)


def checkpoint_matches(request):
    path = Path(request["checkpoint"])
    try:
        before = path.stat()
        digest = checkpoint_digest(path, before.st_ino, before.st_size, before.st_mtime_ns)
        after = path.stat()
        return digest == request["checkpoint_sha256"] and (
            before.st_ino, before.st_size, before.st_mtime_ns
        ) == (after.st_ino, after.st_size, after.st_mtime_ns)
    except OSError:
        return False


def hash_stream(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def discover_checkpoints(q, watches):
    for watch in watches:
        cwd = Path(watch["cwd"])
        for candidate in cwd.glob(watch["glob"]):
            path = candidate.resolve()
            if not path.is_file() or not path.is_relative_to(cwd.resolve()):
                continue
            before = path.stat()
            if before.st_size == 0 or time.time_ns() - before.st_mtime_ns < 10_000_000_000:
                continue
            digest = checkpoint_digest(path, before.st_ino, before.st_size, before.st_mtime_ns)
            after = path.stat()
            if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                continue
            # Scheduling-only changes must not enqueue previously discovered checkpoints again.
            identity = {key: value for key, value in watch.items() if key != "priority"}
            key = json.dumps([identity, str(cwd), digest], sort_keys=True)
            attempt = q / "xpflow" / uuid5(NAMESPACE_URL, key).hex
            if (attempt / "xpflow.json").exists():
                continue
            attempt.mkdir(parents=True, exist_ok=True, mode=0o700)
            def expand(argv):
                return [arg.replace("{checkpoint}", str(path)) for arg in argv]
            options = {"checkpoint": str(path), "checkpoint_sha256": digest, "source": "watch"}
            for field in ("series", "retain_series_best", "quality_gate", "stop_util", "stop_memory", "priority"):
                if field in watch:
                    options[field] = watch[field]
            if watch.get("after_gpu"):
                options["after_gpu"] = expand(watch["after_gpu"])
            enqueue(attempt, watch["name"], "eval", expand(watch["argv"]), cwd, **options)


def record_wait(attempt, reason):
    marker = attempt / "waiting"
    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != reason:
        put(marker, reason)


def wait_reason(attempt, held):
    if (attempt / "cancel").exists():
        return "cancellation_requested"
    if held:
        return "held"
    marker = attempt / "waiting"
    try:
        return marker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return "awaiting_scheduler"


def explain(attempt, cfg):
    request = load(attempt / "xpflow.json")
    status = state(attempt, cfg)
    row = {"attempt": str(attempt), "state": status}
    if status == "queued":
        details = priority_details(request, queue_control(attempt), cfg, time.time_ns())
        row.update(details, reason=wait_reason(attempt, details["held"]))
        if request.get("depends_on"):
            row["depends_on"] = request["depends_on"]
    failure = attempt / "failure"
    if status in TERMINAL and failure.exists():
        row["reason"] = failure.read_text(encoding="utf-8").strip()
    return row


def serve(q):
    children = {}
    eligible_since = {}
    period = 3
    retention = None
    retention_at = 0
    with exclusive(q / "scheduler.lock") as lock:
        if lock is None:
            raise SystemExit("Another scheduler is already running for this queue")
        while True:
            try:
                cfg = settings(q)
                period = cfg["poll_seconds"]
                try:
                    current = idle(cfg)
                except (OSError, subprocess.SubprocessError, ValueError):
                    current = set()
                now = time.monotonic()
                eligible_since = {gpu: eligible_since.get(gpu, now) for gpu in current}
                free = {gpu for gpu, start in eligible_since.items() if now - start >= cfg["admit_seconds"]}
                children = {a: worker for a, worker in children.items() if worker[0].poll() is None}
                discover_checkpoints(q, cfg["checkpoint_watches"])
                storage_ready = shutil.disk_usage(q).free >= cfg["min_free_bytes"]
                def can_start(attempt, request):
                    if request["kind"] == "eval":
                        if cfg["pause_evaluations"]:
                            return "evaluations_paused"
                        if not storage_ready:
                            return "insufficient_disk_space"
                    return True
                with exclusive(q / "queue-policy.lock") as queue_lock:
                    if queue_lock is not None:
                        dispatch(q, free, children, os.environ.copy(), can_start,
                                 lambda _, gpu: eligible_since.pop(gpu, None), cfg, on_wait=record_wait)
                if now - retention_at >= 60 and (retention is None or retention.poll() is not None):
                    retention_at = now
                    retention = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_retain", str(q)],
                                                 start_new_session=True)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
                eligible_since.clear()
                print(f"xpflow: {error}", file=sys.stderr, flush=True)
            time.sleep(period)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    submit = commands.add_parser("submit")
    submit.add_argument("--name", required=True)
    submit.add_argument("--kind", choices=("train", "eval"), required=True)
    submit.add_argument("--cwd", type=Path, required=True)
    submit.add_argument("--checkpoint", type=Path)
    submit.add_argument("--after-gpu-json")
    submit.add_argument("--depends-on", action="append", type=Path, default=[])
    submit.add_argument("--max-retries", type=int)
    submit.add_argument("--quality-gate-json")
    submit.add_argument("--stop-util", default=argparse.SUPPRESS, metavar="PERCENT|off")
    submit.add_argument("--stop-memory", type=int, default=argparse.SUPPRESS, metavar="PERCENT")
    submit.add_argument("--series")
    submit.add_argument("--priority", type=priority_argument, metavar="0..100|auto")
    submit.add_argument("--retain-series-best", action="store_true")
    submit.add_argument("command", nargs=argparse.REMAINDER)
    for name in ("status", "idle", "serve", "leaderboard"):
        commands.add_parser(name)
    queue = commands.add_parser("queue", help="List or update queued jobs")
    queue_actions = queue.add_subparsers(dest="queue_action")
    listing = queue_actions.add_parser("list")
    listing.add_argument("--all", action="store_true", help="Include running and finished jobs")
    update = queue_actions.add_parser("update")
    update.add_argument("attempt", type=Path)
    update.add_argument("--priority", type=priority_argument, default=argparse.SUPPRESS, metavar="0..100|auto")
    hold = update.add_mutually_exclusive_group()
    hold.add_argument("--hold", dest="held", action="store_true", default=argparse.SUPPRESS)
    hold.add_argument("--release", dest="held", action="store_false", default=argparse.SUPPRESS)
    for name in ("retry", "cancel", "explain"):
        commands.add_parser(name).add_argument("attempt", type=Path)
    args = parser.parse_args()
    q = queue_root()
    try:
        cfg = settings(q)
        if args.action == "idle":
            print(json.dumps(sorted(idle(cfg))))
        elif args.action == "serve":
            serve(q)
        elif args.action == "leaderboard":
            for row in ranked(q):
                print(json.dumps(row, ensure_ascii=False))
        elif args.action == "queue":
            if args.queue_action == "update":
                attempt = args.attempt.resolve()
                if attempt not in {p.parent.resolve() for p in requests(q)}:
                    parser.error("Supply an attempt from this queue")
                fields = {key: vars(args)[key] for key in ("priority", "held") if key in vars(args)}
                if not fields:
                    parser.error("Specify --priority, --hold or --release")
                update_queue_entry(q, attempt, fields, cfg)
                print(json.dumps(explain(attempt, cfg), ensure_ascii=False))
            else:
                for row in queue_entries(q, cfg, include_history=getattr(args, "all", False)):
                    print(json.dumps(row, ensure_ascii=False))
        elif args.action == "submit":
            command = args.command[1:] if args.command[:1] == ["--"] else args.command
            if not command or not args.cwd.is_absolute() or not args.cwd.is_dir():
                parser.error("A command and an existing absolute working directory are required")
            if args.max_retries is not None and args.max_retries < 0:
                parser.error("--max-retries must be nonnegative")
            known = {p.parent.resolve() for p in requests(q)}
            dependencies = [dep.resolve() for dep in args.depends_on]
            if not set(dependencies) <= known:
                parser.error("Dependencies must be existing attempts from this queue")
            options = {"max_retries": args.max_retries if args.max_retries is not None else cfg["max_retries"],
                       "source": "submit"}
            if args.priority is not None:
                options["priority"] = args.priority
            if hasattr(args, "stop_util"):
                options["stop_util"] = validate_limit("stop_util", None if args.stop_util == "off" else int(args.stop_util))
            if hasattr(args, "stop_memory"):
                options["stop_memory"] = validate_limit("stop_memory", args.stop_memory)
            if args.quality_gate_json:
                options["quality_gate"] = validate_gate(json.loads(args.quality_gate_json))
            if args.series:
                if args.kind != "eval":
                    parser.error("--series is for eval jobs")
                options["series"] = args.series
            if args.retain_series_best:
                if not args.series:
                    parser.error("--retain-series-best requires --series")
                options["retain_series_best"] = True
            if args.checkpoint:
                if args.kind != "eval" or not args.checkpoint.is_absolute() or not args.checkpoint.is_file():
                    parser.error("--checkpoint requires an existing absolute file and an eval job")
                options["checkpoint"] = str(args.checkpoint)
                info = args.checkpoint.stat()
                options["checkpoint_sha256"] = checkpoint_digest(
                    args.checkpoint, info.st_ino, info.st_size, info.st_mtime_ns)
            if args.after_gpu_json:
                if args.kind != "eval":
                    parser.error("--after-gpu-json is for eval jobs")
                options["after_gpu"] = validate_argv(json.loads(args.after_gpu_json))
            if dependencies:
                options["depends_on"] = list(map(str, dependencies))
            attempt = q / "xpflow" / uuid4().hex
            attempt.mkdir(parents=True, mode=0o700)
            enqueue(attempt, args.name, args.kind, command, args.cwd, **options)
            print(attempt)
        elif args.action in {"retry", "cancel", "explain"}:
            attempt = args.attempt.resolve()
            if attempt not in {p.parent.resolve() for p in requests(q)}:
                parser.error("Supply an attempt from this queue")
            status = state(attempt, cfg)
            if args.action == "explain":
                print(json.dumps(explain(attempt, cfg), ensure_ascii=False))
            elif args.action == "retry":
                if status not in {"failed", "cancelled", "blocked"}:
                    parser.error("Supply a failed, cancelled, or blocked attempt")
                print(retry_attempt(attempt, load(attempt / "xpflow.json"), manual=True))
            else:
                if status in TERMINAL:
                    parser.error("The attempt has already ended")
                put(attempt / "cancel", "requested")
                print(attempt)
        else:
            now = time.time_ns()
            entries = [(path, load(path), queue_control(path.parent)) for path in requests(q)]
            for path, request, control in sorted(entries, key=lambda entry: (
                    *request_order(entry[1], entry[2], cfg, now), str(entry[0]))):
                attempt = path.parent
                row = dict(name=request["name"], kind=request["kind"], state=state(attempt, cfg),
                           attempt=str(attempt))
                for field in ("retry_count", "retry_of", "checkpoint", "checkpoint_sha256", "depends_on"):
                    if field in request:
                        row[field] = request[field]
                for field in ("gpu", "exit", "failure", "gpu.released"):
                    marker = attempt / field
                    if marker.exists():
                        row[field] = marker.read_text().strip()
                print(json.dumps(row, ensure_ascii=False))
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        worker(Path(sys.argv[2]), int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
    elif sys.argv[1:2] == ["_retain"]:
        root = Path(sys.argv[2])
        with exclusive(root / "retention.lock") as lock:
            if lock is not None:
                rankings = settings(root)["series_rankings"]
                retain_artifacts(ranked(root, rankings), rankings)
    else:
        main()
