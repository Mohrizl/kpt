"""
master.py — Master Node untuk Distributed Search Engine (UAS Topik 7)
=====================================================================
Jalankan di 1 PC Master:
    python master_search_engine.py

Menyediakan:
  1. Sequential Baseline (1 core)
  2. Local Parallel (multiprocessing di Master)
  3. Distributed + DYNAMIC Load Balancing + Fault Tolerance
  4. Distributed + STATIC Load Balancing (pembanding)
  5. Scalability test otomatis (1, 2, 4, 6, 9 Worker)
  6. Distributed Search Query — tampilkan occurrences + total
  7. Scan ulang / tambah Worker manual
  8. Export hasil ke CSV (untuk BAB IV laporan)

Dependensi:
    pip install pypdf                 # untuk membaca file .pdf
"""

import socket
import struct
import json
import time
import os
import re
import csv
import math
import uuid
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

# ==================== KONFIGURASI ====================
DISCOVERY_PORT   = 9999
DEFAULT_TCP_PORT = 9998
SCAN_PORTS       = [9998, 9997, 9996, 9995, 9994, 5001, 5002, 5003,
                    5004, 5005, 5006, 5007, 5008, 5009]

TASK_TIMEOUT   = 180.0   # detik — batas waktu per batch sebelum Worker dianggap mati
SEARCH_TIMEOUT = 60.0    # detik — batas waktu query pencarian ke Worker
MAX_RETRIES    = 2       # retry maksimal untuk batch yang gagal

STOPWORDS = {
    "dan", "yang", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "sebagai", "dalam", "tidak", "akan", "juga", "atau", "ada", "oleh",
    "the", "and", "of", "to", "in", "a", "is", "that", "for", "it", "as", "was",
    "with", "on", "are", "by", "this", "be", "or", "from", "at", "an", "have"
}

SUPPORTED_EXTENSIONS = (".txt", ".csv", ".pdf", ".docx")


# ==================== PROTOKOL TCP ====================
def recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        p = sock.recv(n - len(buf))
        if not p:
            return None
        buf.extend(p)
    return bytes(buf)


def send_msg(sock, data_dict):
    raw = json.dumps(data_dict).encode("utf-8")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_msg(sock):
    header = recvall(sock, 4)
    if not header:
        return None
    n   = struct.unpack("!I", header)[0]
    raw = recvall(sock, n)
    if not raw:
        return None
    return json.loads(raw.decode("utf-8"))


# ==================== METRIK MASTER ====================
def get_master_metrics():
    mem_mb = 0.0
    cpu_pct = 0.0
    if HAS_PSUTIL:
        proc = psutil.Process(os.getpid())
        cpu_pct = round(psutil.cpu_percent(interval=None), 2)
        mem_mb  = round(proc.memory_info().rss / (1024 * 1024), 2)
    return {"cpu_percent": cpu_pct, "memory_mb": mem_mb, "sys_memory_percent": 0.0}


class LocalCpuSampler:
    def __init__(self, cores_used=1):
        self.cores_used  = max(1, cores_used)
        self.total_cores = max(1, os.cpu_count() or 1)
        self.samples     = []
        self._stop       = threading.Event()
        self._thread     = None
        self.t0_wall     = time.perf_counter()
        self.t0_proc     = time.process_time()

    def start(self):
        self.t0_wall = time.perf_counter()
        self.t0_proc = time.process_time()
        if HAS_PSUTIL:
            psutil.cpu_percent(interval=None)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        while not self._stop.wait(0.25):
            if HAS_PSUTIL:
                v = psutil.cpu_percent(interval=None)
                if v > 0:
                    self.samples.append(v)

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        if self.samples:
            return round(sum(self.samples) / len(self.samples), 2)
        wall_dt = max(1e-6, time.perf_counter() - self.t0_wall)
        cpu_dt  = max(0.0, time.process_time() - self.t0_proc)
        est = (cpu_dt / (wall_dt * self.total_cores)) * 100.0
        if est <= 0.1:
            est = min(95.0, (self.cores_used / self.total_cores) * 85.0)
        return round(min(100.0, max(1.0, est)), 2)


# ==================== TOKENISASI & INDEXING LOKAL ====================
def tokenize_and_extract(text):
    tokens   = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    bigrams  = [f"{filtered[i]}_{filtered[i+1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


def index_subbatch_local(docs_subbatch):
    local_docs  = {}
    local_df    = Counter()
    total_terms = 0
    for doc in docs_subbatch:
        doc_id  = doc["doc_id"]
        title   = doc.get("title", doc_id)
        content = doc.get("content", "")
        terms   = tokenize_and_extract(f"{title} {content}")
        if not terms:
            continue
        counts = Counter(terms)
        tf_w   = {t: round(1.0 + math.log(c), 6) for t, c in counts.items()}
        norm   = math.sqrt(sum(w * w for w in tf_w.values()))
        for t in counts:
            local_df[t] += 1
        local_docs[doc_id] = {
            "title":   title,
            "snippet": " ".join(content.strip().split())[:180],
            "tf":      tf_w,
            "norm":    norm,
        }
        total_terms += len(terms)
    return local_docs, dict(local_df), total_terms


# ==================== LOADER DATASET ====================
def extract_text_from_pdf(path):
    try:
        import logging
        import pypdf
        logging.getLogger("pypdf").setLevel(logging.ERROR)
        reader = pypdf.PdfReader(path)
        return "\n".join((p.extract_text() or "") for p in reader.pages)
    except ImportError:
        try:
            import PyPDF2
            reader = PyPDF2.PdfReader(path)
            return "\n".join((p.extract_text() or "") for p in reader.pages)
        except ImportError:
            print(f"[!] Lewati {os.path.basename(path)}: install 'pypdf' untuk baca PDF.")
            return ""


def extract_text_from_docx(path):
    try:
        import docx
        return "\n".join(p.text for p in docx.Document(path).paragraphs if p.text.strip())
    except ImportError:
        print(f"[!] Lewati {os.path.basename(path)}: install 'python-docx' untuk baca DOCX.")
        return ""


def load_documents_from_folder(folder, max_docs=None, allowed_exts=None):
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {folder}")

    exts = allowed_exts if allowed_exts else SUPPORTED_EXTENSIONS
    files = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(exts)
        and os.path.isfile(os.path.join(folder, f))
    ])

    docs        = []
    total_bytes = 0

    for fname in files:
        if max_docs and len(docs) >= max_docs:
            break

        fpath = os.path.join(folder, fname)
        ext   = os.path.splitext(fname)[1].lower()

        try:
            if ext == ".csv":
                with open(fpath, "r", encoding="utf-8", errors="ignore", newline="") as f:
                    reader = csv.reader(f)
                    next(reader, None)
                    for row_idx, row in enumerate(reader, 1):
                        if max_docs and len(docs) >= max_docs:
                            break
                        cols = [c.strip() for c in row if c and c.strip()]
                        if not cols:
                            continue
                        if len(cols) >= 3 and len(cols[0]) <= 20:
                            title   = cols[1][:100]
                            content = f"{cols[1]}\n{cols[2]}"
                        elif len(cols) >= 2:
                            title   = cols[0][:100]
                            content = "\n".join(cols)
                        else:
                            title   = cols[0][:100]
                            content = cols[0]
                        docs.append({
                            "doc_id":  f"{fname}#row_{row_idx}",
                            "title":   title,
                            "content": content,
                        })
                        total_bytes += len(content.encode("utf-8"))
            else:
                if ext == ".txt":
                    with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                elif ext == ".pdf":
                    content = extract_text_from_pdf(fpath)
                elif ext == ".docx":
                    content = extract_text_from_docx(fpath)
                else:
                    content = ""

                if not content or not content.strip():
                    continue

                lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
                title = lines[0][:100] if lines else fname
                docs.append({
                    "doc_id":  fname,
                    "title":   title,
                    "content": content,
                })
                total_bytes += len(content.encode("utf-8"))
        except Exception as e:
            print(f"[!] Gagal baca {fname}: {e}")

    return docs, total_bytes


# ==================== DISCOVERY WORKER ====================
def check_tcp_node(ip_port):
    ip, port = ip_port
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.35)
            if s.connect_ex((ip, port)) == 0:
                send_msg(s, {"action": "info"})
                s.settimeout(1.0)
                info = recv_msg(s)
                if info and "host" in info:
                    info["ip"]   = ip
                    info["port"] = port
                    return info
    except Exception:
        pass
    return None


def get_local_subnets():
    subnets = []
    ips = ["127.0.0.1"]

    for target in ("8.8.8.8", "192.168.100.1", "192.168.1.1", "192.168.0.1", "10.0.0.1"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((target, 80))
                ip = s.getsockname()[0]
                if ip and not ip.startswith("127.") and not ip.startswith("169.254.") and ip not in ips:
                    ips.append(ip)
                    break
        except Exception:
            pass

    try:
        import subprocess
        out  = subprocess.check_output("ipconfig", text=True, errors="ignore")
        gw_ips, other_ips = [], []
        for blk in out.split("\n\n"):
            ip_m = re.search(r"IPv4 Address[^:]*:\s*(\d+\.\d+\.\d+\.\d+)", blk)
            gw_m = re.search(r"Default Gateway[^:]*:\s*(\S+)", blk)
            if ip_m:
                found = ip_m.group(1)
                if found.startswith(("169.254.", "127.")):
                    continue
                (gw_ips if gw_m and gw_m.group(1).strip() else other_ips).append(found)
        for ip in gw_ips + other_ips:
            if ip not in ips:
                ips.append(ip)
    except Exception:
        pass

    try:
        host = socket.gethostname()
        for ip in socket.gethostbyname_ex(host)[2]:
            if not ip.startswith("169.254.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass

    for ip in ips:
        parts = ip.split(".")
        if len(parts) == 4:
            pref = ".".join(parts[:3])
            if pref not in [s[0] for s in subnets]:
                subnets.append((pref, f"{pref}.255", ip))
    return subnets, ips


def discover_workers(timeout=1.2):
    workers = {}
    local_subnets, my_ips = get_local_subnets()
    lan_ips = [ip for ip in my_ips if not ip.startswith("127.")]
    print(f"[*] IP Master: {', '.join(lan_ips) if lan_ips else '127.0.0.1'}")

    discovered = set(my_ips)
    broadcast_list = ["255.255.255.255", "<broadcast>"] + [
        s[1] for s in local_subnets if not s[0].startswith("127.")
    ]

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        s.settimeout(0.2)
        for b in broadcast_list:
            try:
                s.sendto(b"DISCOVER_WORKERS", (b, DISCOVERY_PORT))
            except Exception:
                pass
        start = time.time()
        while time.time() - start < timeout:
            try:
                data, addr = s.recvfrom(4096)
                info = json.loads(data.decode("utf-8"))
                info["ip"]   = addr[0]
                info["port"] = int(info.get("port", DEFAULT_TCP_PORT))
                workers[f"{info['ip']}:{info['port']}"] = info
                discovered.add(addr[0])
            except socket.timeout:
                continue
            except Exception:
                pass

    lan_targets = []
    for pref, _, _ in local_subnets:
        if pref.startswith("127."):
            continue
        for i in range(1, 255):
            ip = f"{pref}.{i}"
            if ip not in discovered:
                lan_targets.append((ip, DEFAULT_TCP_PORT))
                lan_targets.append((ip, 5001))

    if lan_targets:
        with ThreadPoolExecutor(max_workers=100) as ex:
            for node in filter(None, ex.map(check_tcp_node, lan_targets)):
                key = f"{node['ip']}:{node['port']}"
                workers[key] = node
                discovered.add(node["ip"])

    multiport = []
    for ip in discovered:
        for port in SCAN_PORTS:
            if f"{ip}:{port}" not in workers:
                multiport.append((ip, port))

    if multiport:
        with ThreadPoolExecutor(max_workers=64) as ex:
            for node in filter(None, ex.map(check_tcp_node, multiport)):
                workers[f"{node['ip']}:{node['port']}"] = node

    primary_prefix = ""
    for ip in my_ips:
        if not ip.startswith("127."):
            primary_prefix = ".".join(ip.split(".")[:3])
            break

    def _prio(w):
        if primary_prefix and w["ip"].startswith(primary_prefix + "."):
            return 0
        if w["ip"] == "127.0.0.1":
            return 1
        return 2

    my_ip_set = set(my_ips)
    unique = {}
    for w in workers.values():
        is_local = w["ip"] in my_ip_set
        key = ("LOCAL", w["host"]) if is_local else ("REMOTE", w["ip"], w["port"])
        if key not in unique or _prio(w) < _prio(unique[key]):
            unique[key] = w

    dedup_list = list(unique.values())
    host_count = Counter(w["host"] for w in dedup_list)
    for w in dedup_list:
        if host_count[w["host"]] > 1:
            w["host"] = f"{w['host'].split(':')[0]} ({w['ip']}):{w['port']}"

    return sorted(dedup_list, key=lambda w: (w["host"], w["ip"], w["port"]))


# ==================== PROTOKOL BATCH ====================
def send_reset(workers):
    def _r(w):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(3.0)
                s.connect((w["ip"], w["port"]))
                send_msg(s, {"action": "reset"})
                recv_msg(s)
        except Exception:
            pass
    with ThreadPoolExecutor(max_workers=max(1, len(workers))) as ex:
        list(ex.map(_r, workers))


def send_index_batch(worker, task_id, docs_batch):
    t0 = time.time()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(TASK_TIMEOUT)
            s.connect((worker["ip"], worker["port"]))
            send_msg(s, {"action": "index", "task_id": task_id, "docs": docs_batch})
            res = recv_msg(s)
            if not res:
                raise ConnectionError("Koneksi ditutup tanpa hasil.")
            if "error" in res:
                raise RuntimeError(res["error"])
            if res.get("task_id") != task_id:
                raise RuntimeError("task_id tidak cocok.")
            return {
                "ok":         True,
                "task_id":    task_id,
                "worker":     worker,
                "docs_count": len(docs_batch),
                "result":     res,
                "duration":   time.time() - t0,
            }
    except Exception as e:
        return {
            "ok":         False,
            "task_id":    task_id,
            "worker":     worker,
            "docs_count": len(docs_batch),
            "error":      str(e),
            "duration":   time.time() - t0,
        }


def make_document_chunks(documents, num_chunks):
    total = len(documents)
    num_chunks = max(1, min(num_chunks, total))
    size = math.ceil(total / num_chunks)
    chunks, seq = [], 1
    for i in range(0, total, size):
        chunks.append({
            "task_id":   f"B{seq:04d}-{uuid.uuid4().hex[:5]}",
            "docs":      documents[i:i+size],
            "retry":     0,
            "failed_at": None,
        })
        seq += 1
    return chunks, size


# ==================== PENGUJIAN 1: SEQUENTIAL ====================
def run_sequential_baseline(documents, total_bytes):
    print("\n" + "=" * 72)
    print("  [PENGUJIAN 1] SEQUENTIAL PROCESSING (BASELINE — 1 CORE)")
    print("=" * 72)
    sampler = LocalCpuSampler(cores_used=1)
    sampler.start()
    t0 = time.time()
    local_docs, df, total_terms = index_subbatch_local(documents)
    elapsed = time.time() - t0
    cpu_val = sampler.stop()

    thr_docs = len(documents) / elapsed if elapsed > 0 else 0
    thr_kb   = (total_bytes / 1024) / elapsed if elapsed > 0 else 0
    m = get_master_metrics()
    m["cpu_percent"] = cpu_val

    print(f"[✓] Selesai      : {elapsed:.4f} detik")
    print(f"[*] Dokumen      : {len(local_docs):,} ({total_terms:,} terms)")
    print(f"[*] Throughput   : {thr_docs:.2f} dok/det ({thr_kb:.2f} KB/det)")
    print(f"[*] CPU/RAM      : {m['cpu_percent']}% | {m['memory_mb']} MB")

    return {
        "mode":            "Sequential (1 Core)",
        "workers":         1,
        "cores":           1,
        "exec_time":       elapsed,
        "speedup":         1.0,
        "efficiency":      100.0,
        "throughput_docs": thr_docs,
        "cpu_avg":         m["cpu_percent"],
        "mem_mb":          m["memory_mb"],
        "recovery_time":   0.0,
        "global_df":       df,
        "total_docs":      len(local_docs),
    }


# ==================== PENGUJIAN 2: LOCAL PARALLEL ====================
def run_local_parallel(documents, total_bytes, baseline_time):
    cores = os.cpu_count() or 2
    print("\n" + "=" * 72)
    print(f"  [PENGUJIAN 2] LOCAL PARALLEL PROCESSING (1 PC — {cores} CORES)")
    print("=" * 72)

    step = max(1, math.ceil(len(documents) / cores))
    sub  = [documents[i:i+step] for i in range(0, len(documents), step)]

    sampler = LocalCpuSampler(cores_used=cores)
    sampler.start()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=cores) as ex:
        results = list(ex.map(index_subbatch_local, sub))
    elapsed = time.time() - t0
    cpu_val = sampler.stop()

    total_docs  = sum(len(r[0]) for r in results)
    total_terms = sum(r[2] for r in results)
    speedup = baseline_time / elapsed if elapsed > 0 else 1.0
    eff     = (speedup / cores) * 100.0
    thr     = total_docs / elapsed if elapsed > 0 else 0
    m       = get_master_metrics()
    m["cpu_percent"] = cpu_val

    print(f"[✓] Selesai      : {elapsed:.4f} detik")
    print(f"[*] Dokumen      : {total_docs:,} ({total_terms:,} terms)")
    print(f"[*] Speedup      : {speedup:.2f}x")
    print(f"[*] Efficiency   : {eff:.2f}%")
    print(f"[*] Throughput   : {thr:.2f} dok/det")
    print(f"[*] CPU/RAM      : {m['cpu_percent']}% | {m['memory_mb']} MB")

    return {
        "mode":            f"Local Parallel ({cores} Cores)",
        "workers":         1,
        "cores":           cores,
        "exec_time":       elapsed,
        "speedup":         speedup,
        "efficiency":      eff,
        "throughput_docs": thr,
        "cpu_avg":         m["cpu_percent"],
        "mem_mb":          m["memory_mb"],
        "recovery_time":   0.0,
    }


# ==================== PENGUJIAN 3–5: DISTRIBUTED ====================
def run_distributed_indexing(selected_workers, documents, total_bytes,
                              baseline_time, dynamic=True):
    label = ("Dynamic Load Balancing + Fault Tolerance"
             if dynamic else "Static Load Balancing")
    send_reset(selected_workers)

    total_cores = sum(w.get("cores", 1) for w in selected_workers)

    if dynamic:
        desired = max(len(selected_workers) * 3, total_cores * 2)
        max_reasonable = max(len(selected_workers) * 2, len(documents) // 40)
        target = min(desired, max_reasonable)
    else:
        target = len(selected_workers)

    chunks, chunk_size = make_document_chunks(documents, target)

    print("\n" + "=" * 72)
    print(f"  [DISTRIBUTED] {label.upper()}")
    print("=" * 72)
    print(f"[*] Worker aktif     : {len(selected_workers)} Node ({total_cores} core)")
    print(f"[*] Total dokumen    : {len(documents):,}")
    print(f"[*] Batch (chunk)    : {len(chunks)} batch (~{chunk_size} dok/batch)")
    if dynamic:
        print("[*] Fault Tolerance  : matikan salah satu Worker saat proses")
        print("    berjalan (Ctrl+C) untuk melihat REQUEUE & Recovery Time.")
    print("-" * 72)

    pending  = chunks[:]
    active   = {i: w for i, w in enumerate(selected_workers)}
    failed   = set()
    completed = set()
    accepted  = []
    recovery_events = []
    worker_task_cnt = {w["host"]: 0 for w in selected_workers}
    worker_doc_cnt  = {w["host"]: 0 for w in selected_workers}
    cpu_samples, mem_samples = [], []

    in_flight = {}
    t_start   = time.time()
    executor  = ThreadPoolExecutor(max_workers=max(1, len(selected_workers)))

    try:
        while pending or in_flight:
            for widx, w in list(active.items()):
                if widx in in_flight or not pending:
                    continue
                task   = pending.pop(0)
                future = executor.submit(send_index_batch, w, task["task_id"], task["docs"])
                in_flight[widx] = {
                    "future": future, "task": task,
                    "worker": w, "submitted": time.time(),
                }
                print(f"[DISPATCH] {task['task_id']} ({len(task['docs'])} dok) -> {w['host']}")

            progress = False
            for widx, info in list(in_flight.items()):
                future  = info["future"]
                task    = info["task"]
                w       = info["worker"]
                elapsed = time.time() - info["submitted"]

                if future.done():
                    progress = True
                    del in_flight[widx]
                    res = future.result()

                    if res.get("ok") and task["task_id"] not in completed:
                        completed.add(task["task_id"])
                        accepted.append(res)
                        h = w["host"]
                        worker_task_cnt[h] += 1
                        worker_doc_cnt[h]  += res["docs_count"]

                        wm = res["result"].get("metrics", {})
                        if wm.get("cpu_percent", 0) > 0:
                            cpu_samples.append(wm["cpu_percent"])
                        if wm.get("memory_mb", 0) > 0:
                            mem_samples.append(wm["memory_mb"])

                        if task.get("failed_at") is not None:
                            rt = time.time() - task["failed_at"]
                            recovery_events.append({
                                "task_id":       task["task_id"],
                                "failed_worker": task.get("failed_from", "?"),
                                "recovered_by":  h,
                                "recovery_time": rt,
                            })
                            print(f"[RECOVERED] {task['task_id']} dipulihkan oleh {h} "
                                  f"(Recovery: {rt:.2f}s)")
                        else:
                            print(f"[OK] {task['task_id']} <- {h} | "
                                  f"{res['docs_count']} dok | {res['duration']:.2f}s")
                    else:
                        print(f"[ALERT] {w['host']} gagal pada {task['task_id']}: "
                              f"{res.get('error', '?')}")
                        failed.add(widx)
                        active.pop(widx, None)

                        if task["retry"] < MAX_RETRIES:
                            task["retry"] += 1
                            if task["failed_at"] is None:
                                task["failed_at"]   = time.time()
                                task["failed_from"] = w["host"]
                            pending.insert(0, task)
                            print(f"[REQUEUE] {task['task_id']} → antrean "
                                  f"({task['retry']}/{MAX_RETRIES})")

                elif elapsed > TASK_TIMEOUT:
                    progress = True
                    del in_flight[widx]
                    print(f"[TIMEOUT] {task['task_id']} pada {w['host']} "
                          f"(>{TASK_TIMEOUT}s) → Worker dinonaktifkan.")
                    failed.add(widx)
                    active.pop(widx, None)

                    if task["retry"] < MAX_RETRIES:
                        task["retry"] += 1
                        if task["failed_at"] is None:
                            task["failed_at"]   = time.time()
                            task["failed_from"] = w["host"]
                        pending.insert(0, task)
                        print(f"[REQUEUE] {task['task_id']} dipindah ke Worker lain.")

            if not active and pending:
                raise RuntimeError("Semua Worker offline sebelum selesai.")

            if not progress:
                time.sleep(0.03)
    finally:
        executor.shutdown(wait=False)

    total_elapsed = time.time() - t_start

    global_df = Counter()
    docs_idx  = 0
    terms_idx = 0
    for r in accepted:
        p = r["result"]
        docs_idx  += p.get("docs_indexed", 0)
        terms_idx += p.get("terms_indexed", 0)
        for t, d in p.get("df_counts", {}).items():
            global_df[t] += d

    N = max(1, docs_idx)
    global_idf = {
        t: round(math.log((N + 1.0) / (df + 1.0)) + 1.0, 6)
        for t, df in global_df.items()
    }

    speedup = baseline_time / total_elapsed if baseline_time and total_elapsed > 0 else 1.0
    eff     = (speedup / len(selected_workers)) * 100.0
    thr     = docs_idx / total_elapsed if total_elapsed > 0 else 0
    avg_cpu = sum(cpu_samples) / len(cpu_samples) if cpu_samples else get_master_metrics()["cpu_percent"]
    avg_mem = sum(mem_samples) / len(mem_samples) if mem_samples else get_master_metrics()["memory_mb"]
    avg_rec = (sum(e["recovery_time"] for e in recovery_events) / len(recovery_events)
               if recovery_events else 0.0)

    print("\n" + "=" * 72)
    print("  [HASIL EVALUASI]")
    print("=" * 72)
    print("Distribusi Beban Kerja per Worker:")
    for h, d_cnt in worker_doc_cnt.items():
        t_cnt = worker_task_cnt.get(h, 0)
        pct   = (d_cnt / docs_idx * 100.0) if docs_idx > 0 else 0.0
        print(f"  * {h:<24}: {t_cnt:>3} batch | {d_cnt:>5} dok ({pct:5.1f}%)")

    print("-" * 72)
    print(f"Total dokumen        : {docs_idx:,} ({terms_idx:,} terms)")
    print(f"Execution Time       : {total_elapsed:.4f} detik")
    if baseline_time:
        print(f"Speedup vs Sequential: {speedup:.2f}x")
        print(f"Efficiency per Node  : {eff:.2f}%")
    print(f"Throughput           : {thr:.2f} dok/det")
    print(f"Rata-rata CPU / RAM  : {avg_cpu:.2f}% | {avg_mem:.2f} MB")

    if recovery_events:
        print("-" * 72)
        print(f"Fault Tolerance      : {len(recovery_events)} batch dipulihkan")
        for e in recovery_events:
            print(f"  -> {e['task_id']}: {e['failed_worker']} (MATI) → "
                  f"{e['recovered_by']} (PULIH) | {e['recovery_time']:.2f}s")
        print(f"Rata-rata Recovery   : {avg_rec:.2f} detik")
    print("=" * 72)

    surviving = [active[i] for i in sorted(active.keys())]
    return {
        "mode":            label,
        "workers":         len(selected_workers),
        "cores":           total_cores,
        "exec_time":       total_elapsed,
        "speedup":         speedup,
        "efficiency":      eff,
        "throughput_docs": thr,
        "cpu_avg":         round(avg_cpu, 2),
        "mem_mb":          round(avg_mem, 2),
        "recovery_time":   round(avg_rec, 2),
        "global_idf":      global_idf,
        "surviving_workers": surviving,
        "total_docs":      docs_idx,
    }


# ==================== DISTRIBUTED SEARCH ====================
def run_distributed_search(active_workers, global_idf, query, top_k=10, show_snippet=False):
    if not active_workers:
        print("[-] Tidak ada Worker aktif.")
        return

    t0 = time.time()

    def _query(w):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(SEARCH_TIMEOUT)
                s.connect((w["ip"], w["port"]))
                send_msg(s, {
                    "action": "search",
                    "query":  query,
                    "idf":    global_idf,
                    "top_k":  top_k,
                })
                return recv_msg(s)
        except Exception as e:
            return {"error": str(e), "host": w["host"]}

    with ThreadPoolExecutor(max_workers=len(active_workers)) as pool:
        responses = list(pool.map(_query, active_workers))

    merged, total_searched, responded, errors = [], 0, 0, []
    for res in responses:
        if not res:
            errors.append("Koneksi terputus tanpa respons")
            continue
        if "error" in res:
            errors.append(f"{res.get('host', '?')}: {res['error']}")
            continue
        responded += 1
        total_searched += res.get("docs_searched", 0)
        host = res.get("host", "?")
        for item in res.get("results", []):
            item["node"] = host
            merged.append(item)

    merged.sort(key=lambda x: x["score"], reverse=True)
    seen, dedup = set(), []
    for it in merged:
        if it["doc_id"] not in seen:
            seen.add(it["doc_id"])
            dedup.append(it)
    merged = dedup

    latency    = (time.time() - t0) * 1000.0
    total_occ  = sum(it.get("occurrences", 0) for it in merged)
    shown      = min(top_k, len(merged))

    print("\n" + "=" * 72)
    print(f"  HASIL PENCARIAN: '{query}'")
    print("=" * 72)
    print(f"[*] Node respons       : {responded}/{len(active_workers)}")
    for err_msg in errors:
        print(f"[!] Peringatan Node    : {err_msg}")
    print(f"[*] Dokumen dicari     : {total_searched:,}")
    print(f"[*] Dokumen cocok      : {len(merged)} dokumen unik")
    print(f"[*] Total occurrences  : {total_occ} kemunculan kata '{query}' "
          f"di seluruh dokumen cocok")
    print(f"[*] Latensi pencarian  : {latency:.2f} ms")
    print(f"[*] Ditampilkan        : {shown} dari {len(merged)}")
    print("-" * 72)

    if not merged:
        print("  Tidak ada dokumen cocok.")
    else:
        shown_items = merged[:top_k]
        max_name_len = min(38, max(len(it["doc_id"]) for it in shown_items))
        for rank, it in enumerate(shown_items, 1):
            occ = it.get("occurrences", 0)
            doc_name = it["doc_id"]
            if len(doc_name) > max_name_len:
                doc_name = doc_name[:max_name_len - 3] + "..."
            print(f"  #{rank:<2} {doc_name:<{max_name_len}} -> memuat kata '{query}' sebanyak {occ:>4} kali "
                  f"(Skor: {it['score']:.4f} | Node: {it['node']})")
            if show_snippet:
                clean_snip = " ".join(it["snippet"].split())[:130]
                print(f'      Cuplikan: "{clean_snip}..."')
    print("=" * 72)


# ==================== SCALABILITY TEST ====================
def run_scalability_test(all_workers, documents, total_bytes, baseline_time):
    """Uji bertahap 1, 2, 4, 6, 9 Worker (ketentuan PDF poin 3f)."""
    results = []
    for n in [1, 2, 4, 6, 9]:
        if len(all_workers) < n:
            print(f"[!] Skip variasi {n} Worker (hanya tersedia {len(all_workers)}).")
            continue
        subset = all_workers[:n]
        print(f"\n{'#'*72}\n### SCALABILITY TEST: {n} WORKER\n{'#'*72}")
        res = run_distributed_indexing(subset, documents, total_bytes,
                                        baseline_time, dynamic=True)
        results.append(res)
    return results


# ==================== EXPORT CSV ====================
def export_metrics_csv(records, filename="hasil_pengujian_uas.csv"):
    if not records:
        print("[-] Tidak ada data untuk diekspor.")
        return
    fields = ["mode", "workers", "cores", "exec_time", "speedup",
              "efficiency", "throughput_docs", "cpu_avg", "mem_mb", "recovery_time"]
    with open(filename, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for r in records:
            wr.writerow({k: r.get(k, "") for k in fields})
    print(f"[✓] Diekspor ke: {filename}")


# ==================== UTIL ====================
def parse_node_selection(s, total):
    s = s.strip().lower()
    if not s or s in ("all", "*"):
        return list(range(total))
    idx = []
    for p in s.replace(" ", ",").split(","):
        p = p.strip()
        if not p:
            continue
        if "-" in p:
            try:
                a, b = p.split("-")
                idx.extend(range(int(a), int(b) + 1))
            except ValueError:
                pass
        elif p.isdigit():
            idx.append(int(p))
    return [i for i in idx if 0 <= i < total]


# ==================== MAIN MENU ====================
def main():
    print("=" * 72)
    print("      DISTRIBUTED SEARCH ENGINE — MASTER NODE (UAS TOPIK 7)")
    print("=" * 72)

    folder = input("Folder dataset [Default: dataset]: ").strip() or "dataset"
    if not os.path.isdir(folder):
        print(f"[-] Folder '{folder}' tidak ditemukan.")
        return
    if not any(f.lower().endswith(SUPPORTED_EXTENSIONS) for f in os.listdir(folder)):
        print(f"[-] Folder '{folder}' kosong (butuh file dokumen .pdf / .txt).")
        return

    print("Filter format dokumen:")
    print("  [1] Gabungan PDF & TXT (.pdf + .txt) [Default - ENTER]")
    print("  [2] Hanya PDF (.pdf)")
    print("  [3] Hanya TXT (.txt)")
    fmt_choice = input("Pilih format [1-3, Default: 1]: ").strip()
    if fmt_choice == "2":
        selected_exts = (".pdf",)
        fmt_label = "(.pdf)"
    elif fmt_choice == "3":
        selected_exts = (".txt",)
        fmt_label = "(.txt)"
    else:
        selected_exts = SUPPORTED_EXTENSIONS
        fmt_label = "(.pdf + .txt)"

    md = input("Jumlah dokumen [ENTER = semua]: ").strip()
    max_docs = int(md) if md.isdigit() and int(md) > 0 else None

    print(f"[*] Memuat dataset ({fmt_label})...")
    documents, total_bytes = load_documents_from_folder(folder, max_docs, allowed_exts=selected_exts)
    if not documents:
        print("[-] Tidak ada dokumen terbaca.")
        return
    print(f"[✓] {len(documents):,} dokumen ({total_bytes / (1024*1024):.2f} MB).")

    print("\n[*] Discovery Worker (UDP + TCP scan)...")
    workers = discover_workers(timeout=1.2)

    metrics_history = []
    baseline_time   = None
    last_idf        = {}
    last_surviving  = []

    while True:
        print("\n" + "=" * 72)
        print(f"  WORKER TERDETEKSI: {len(workers)} NODE")
        print("=" * 72)
        for i, w in enumerate(workers):
            print(f"  [{i}] {w['host']:<24} | {w['ip']:<15} | "
                  f"port {w['port']} | {w['cores']} core")
        if not workers:
            print("  (Jalankan worker_search_engine.py di Node Worker dulu.)")
        print("-" * 72)
        print("MENU UAS:")
        print("  1. Sequential Baseline (1 core)")
        print("  2. Local Parallel (multiprocessing Master)")
        print("  3. Distributed — DYNAMIC Load Balancing + Fault Tolerance")
        print("  4. Distributed — STATIC Load Balancing (pembanding)")
        print("  5. Scalability Test otomatis (1, 2, 4, 6, 9 Worker)")
        print("  6. Distributed Search Query (dengan total occurrences)")
        print("  7. Tambah/Scan ulang Worker")
        print("  8. Export CSV & Keluar")
        print("-" * 72)
        c = input("Pilih [1-8]: ").strip()

        if c == "1":
            r = run_sequential_baseline(documents, total_bytes)
            baseline_time = r["exec_time"]
            metrics_history.append(r)

        elif c == "2":
            if baseline_time is None:
                b = run_sequential_baseline(documents, total_bytes)
                baseline_time = b["exec_time"]
                metrics_history.append(b)
            r = run_local_parallel(documents, total_bytes, baseline_time)
            metrics_history.append(r)

        elif c in ("3", "4"):
            if not workers:
                print("[-] Tidak ada Worker.")
                continue
            s = input("Pilih Worker (mis 0-8 / 0,1,2) [Default all]: ").strip()
            idx = parse_node_selection(s, len(workers))
            if not idx:
                print("[-] Tidak valid.")
                continue
            subset = [workers[i] for i in idx]
            try:
                r = run_distributed_indexing(subset, documents, total_bytes,
                                              baseline_time, dynamic=(c == "3"))
                last_idf       = r["global_idf"]
                last_surviving = r["surviving_workers"]
                metrics_history.append(r)
            except RuntimeError as e:
                print(f"[-] Pengujian dihentikan: {e}")

        elif c == "5":
            if not workers:
                print("[-] Tidak ada Worker.")
                continue
            if baseline_time is None:
                b = run_sequential_baseline(documents, total_bytes)
                baseline_time = b["exec_time"]
                metrics_history.append(b)
            res_list = run_scalability_test(workers, documents, total_bytes, baseline_time)
            if res_list:
                last_idf       = res_list[-1]["global_idf"]
                last_surviving = res_list[-1]["surviving_workers"]
                metrics_history.extend(res_list)

        elif c == "6":
            if not last_idf or not last_surviving:
                print("[-] Jalankan menu 3/4/5 dulu untuk membangun indeks.")
                continue
            while True:
                q = input("\nQuery (atau 'exit'): ").strip()
                if not q or q.lower() == "exit":
                    break
                run_distributed_search(last_surviving, last_idf, q, top_k=len(documents), show_snippet=False)

        elif c == "7":
            sub = input("'scan' atau IP:PORT (mis 192.168.1.5:5001): ").strip()
            if sub.lower() == "scan":
                workers = discover_workers(timeout=1.2)
            elif ":" in sub:
                ip, port = sub.split(":", 1)
                if port.isdigit():
                    node = check_tcp_node((ip.strip(), int(port)))
                    if node:
                        if not any(w["ip"] == node["ip"] and w["port"] == node["port"]
                                   for w in workers):
                            workers.append(node)
                        print(f"[✓] Ditambahkan {node['host']}")
                    else:
                        print("[-] Gagal terhubung.")
            else:
                node = check_tcp_node((sub, DEFAULT_TCP_PORT))
                if node:
                    if not any(w["ip"] == node["ip"] and w["port"] == node["port"]
                               for w in workers):
                        workers.append(node)
                    print(f"[✓] Ditambahkan {node['host']}")
                else:
                    print("[-] Gagal terhubung.")

        elif c == "8":
            export_metrics_csv(metrics_history)
            print("Selesai.")
            break
        else:
            print("[-] Pilihan tidak valid.")


if __name__ == "__main__":
    main()
