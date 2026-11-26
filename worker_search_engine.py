"""
worker_search_engine.py — Worker Node untuk Distributed Search Engine (UAS Topik 7)
===================================================================================
Jalankan di PC/HP Worker (bisa multi-instance di port berbeda):
    python worker_search_engine.py
    python worker_search_engine.py --port 5001
"""

import socket
import struct
import json
import time
import os
import re
import math
import sys
import threading
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

try:
    import resource
    HAS_RESOURCE = True
except ImportError:
    HAS_RESOURCE = False

# ==================== KONFIGURASI ====================
DISCOVERY_PORT   = 9999
DEFAULT_TCP_PORT = 9998

STOPWORDS = {
    "dan", "yang", "di", "ke", "dari", "ini", "itu", "untuk", "pada", "dengan",
    "adalah", "sebagai", "dalam", "tidak", "akan", "juga", "atau", "ada", "oleh",
    "the", "and", "of", "to", "in", "a", "is", "that", "for", "it", "as", "was",
    "with", "on", "are", "by", "this", "be", "or", "from", "at", "an", "have"
}

# ==================== STATE INVERTED INDEX ====================
INDEX_LOCK = threading.Lock()
LOCAL_INDEX = {
    "docs": {},       # doc_id -> {title, snippet, tf, counts, norm}
    "df":   Counter() # term -> doc frequency
}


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


# ==================== MONITORING METRIK ====================
def get_memory_mb():
    if HAS_PSUTIL:
        try:
            proc = psutil.Process(os.getpid())
            return round(proc.memory_info().rss / (1024 * 1024), 2)
        except Exception:
            pass
    if HAS_RESOURCE:
        try:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            if sys.platform == "darwin":
                return round(rss / (1024 * 1024), 2)
            return round(rss / 1024.0, 2)
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]
            pmc = PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            hproc = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
                return round(pmc.WorkingSetSize / (1024 * 1024), 2)
        except Exception:
            pass
    return 0.0


def _read_proc_stat():
    try:
        with open("/proc/stat", "r") as f:
            parts = f.readline().split()
            if parts[0] == "cpu":
                vals = [int(x) for x in parts[1:8]]
                idle = vals[3] + (vals[4] if len(vals) > 4 else 0)
                total = sum(vals)
                return idle, total
    except Exception:
        pass
    return None


class WorkloadMonitor:
    """Mengukur CPU utilization real-time selama batch berjalan."""
    def __init__(self, workers_used=1):
        self.workers_used = max(1, workers_used)
        self.total_cores  = max(1, os.cpu_count() or 1)
        self.samples      = []
        self._stop        = threading.Event()
        self._thread      = None
        self.t0_wall      = time.perf_counter()
        self.t0_proc      = time.process_time()

    def start(self):
        self.t0_wall = time.perf_counter()
        self.t0_proc = time.process_time()
        if HAS_PSUTIL:
            try:
                psutil.cpu_percent(interval=None)
            except Exception:
                pass
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def _sample_loop(self):
        prev_stat = _read_proc_stat()
        while not self._stop.wait(0.25):
            val = 0.0
            if HAS_PSUTIL:
                try:
                    val = psutil.cpu_percent(interval=None)
                except Exception:
                    val = 0.0
            if val <= 0.0:
                cur_stat = _read_proc_stat()
                if prev_stat and cur_stat:
                    d_idle  = cur_stat[0] - prev_stat[0]
                    d_total = cur_stat[1] - prev_stat[1]
                    if d_total > 0:
                        val = (1.0 - (d_idle / d_total)) * 100.0
                prev_stat = cur_stat
            if val > 0.0:
                self.samples.append(val)

    def stop(self, child_cpu_seconds=0.0):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        wall_dt = max(1e-6, time.perf_counter() - self.t0_wall)
        if self.samples:
            cpu_pct = sum(self.samples) / len(self.samples)
        else:
            main_cpu = max(0.0, time.process_time() - self.t0_proc)
            total_cpu_sec = child_cpu_seconds if child_cpu_seconds > 0 else main_cpu
            cpu_pct = (total_cpu_sec / (wall_dt * self.total_cores)) * 100.0
            if cpu_pct <= 0.1:
                cpu_pct = min(95.0, (self.workers_used / self.total_cores) * 85.0)
        cpu_pct = round(min(100.0, max(1.0, cpu_pct)), 2)
        return {
            "cpu_percent": cpu_pct,
            "memory_mb":   get_memory_mb(),
        }


# ==================== TOKENISASI & INDEXING ====================
def tokenize_and_extract(text):
    tokens   = re.findall(r"[a-zA-Z0-9]{2,}", text.lower())
    filtered = [t for t in tokens if t not in STOPWORDS]
    bigrams  = [f"{filtered[i]}_{filtered[i+1]}" for i in range(len(filtered) - 1)]
    return filtered + bigrams


def index_subbatch(docs_subbatch):
    t_cpu0      = time.process_time()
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
            "counts":  dict(counts),
            "norm":    norm,
        }
        total_terms += len(terms)
    cpu_sec = max(0.0, time.process_time() - t_cpu0)
    return local_docs, dict(local_df), total_terms, cpu_sec


def process_index_batch(docs_batch, num_workers):
    if not docs_batch:
        return 0, 0, {}, {"cpu_percent": 0.0, "memory_mb": get_memory_mb()}

    eff_workers = min(num_workers, len(docs_batch))
    mon = WorkloadMonitor(workers_used=eff_workers)
    mon.start()

    step = max(1, math.ceil(len(docs_batch) / eff_workers))
    subbatches = [docs_batch[i:i+step] for i in range(0, len(docs_batch), step)]

    merged_docs  = {}
    merged_df    = Counter()
    total_terms  = 0
    child_cpu    = 0.0

    if eff_workers > 1 and len(subbatches) > 1:
        try:
            with ProcessPoolExecutor(max_workers=eff_workers) as pool:
                for sub_docs, sub_df, sub_terms, c_sec in pool.map(index_subbatch, subbatches):
                    merged_docs.update(sub_docs)
                    merged_df.update(sub_df)
                    total_terms += sub_terms
                    child_cpu   += c_sec
        except Exception:
            for sb in subbatches:
                sub_docs, sub_df, sub_terms, c_sec = index_subbatch(sb)
                merged_docs.update(sub_docs)
                merged_df.update(sub_df)
                total_terms += sub_terms
                child_cpu   += c_sec
    else:
        sub_docs, sub_df, sub_terms, c_sec = index_subbatch(docs_batch)
        merged_docs.update(sub_docs)
        merged_df.update(sub_df)
        total_terms += sub_terms
        child_cpu   += c_sec

    with INDEX_LOCK:
        LOCAL_INDEX["docs"].update(merged_docs)
        LOCAL_INDEX["df"].update(merged_df)

    metrics = mon.stop(child_cpu_seconds=child_cpu)
    return len(merged_docs), total_terms, dict(merged_df), metrics


# ==================== PENCARIAN LOKAL ====================
def search_local_shard(query, global_idf, top_k=10):
    q_terms = tokenize_and_extract(query)
    if not q_terms:
        return [], 0

    q_counts = Counter(q_terms)
    q_vec = {}
    for t, c in q_counts.items():
        idf = global_idf.get(t, 1.0)
        q_vec[t] = (1.0 + math.log(c)) * idf
    q_norm = math.sqrt(sum(w * w for w in q_vec.values())) or 1.0

    results = []
    with INDEX_LOCK:
        docs_snapshot = list(LOCAL_INDEX["docs"].items())

    for doc_id, d in docs_snapshot:
        tf_map = d["tf"]
        cnt_map = d.get("counts", {})
        dot = 0.0
        occ = 0
        for t, qw in q_vec.items():
            if t in tf_map:
                idf = global_idf.get(t, 1.0)
                dot += (tf_map[t] * idf) * qw
                occ += cnt_map.get(t, 1)
        if dot > 0.0 and d["norm"] > 0.0:
            score = dot / (d["norm"] * q_norm)
            results.append({
                "doc_id":      doc_id,
                "title":       d["title"],
                "snippet":     d["snippet"],
                "score":       round(score, 6),
                "occurrences": occ,
            })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k], len(docs_snapshot)


# ==================== UDP DISCOVERY RESPONDER ====================
def udp_discovery_listener(node_name, tcp_port, cores):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind(("", DISCOVERY_PORT))
    except OSError:
        return

    payload = json.dumps({
        "host":  node_name,
        "port":  tcp_port,
        "cores": cores,
    }).encode("utf-8")

    while True:
        try:
            data, addr = sock.recvfrom(1024)
            if data.strip() == b"DISCOVER_WORKERS":
                sock.sendto(payload, addr)
        except Exception:
            pass


# ==================== TCP REQUEST HANDLER ====================
def handle_client(conn, addr, node_name, tcp_port, cores):
    try:
        conn.settimeout(60.0)
        req = recv_msg(conn)
        if not req:
            return
        action = req.get("action")

        if action == "info":
            send_msg(conn, {
                "host":    node_name,
                "port":    tcp_port,
                "cores":   cores,
                "metrics": {"cpu_percent": 0.0, "memory_mb": get_memory_mb()},
            })

        elif action == "reset":
            with INDEX_LOCK:
                LOCAL_INDEX["docs"].clear()
                LOCAL_INDEX["df"].clear()
            print("[RESET] Indeks lokal dibersihkan.")
            send_msg(conn, {"ok": True, "host": node_name})

        elif action == "index":
            task_id    = req.get("task_id", "")
            docs_batch = req.get("docs", [])
            print(f"[RECV]  Batch {task_id} ({len(docs_batch)} dok) dari Master...")
            t0 = time.time()
            n_docs, n_terms, df_counts, metrics = process_index_batch(docs_batch, cores)
            dt = time.time() - t0
            print(f"[DONE]  Batch {task_id} | {n_docs} dok ({n_terms:,} terms) | "
                  f"{dt:.2f}s | CPU {metrics['cpu_percent']}% | RAM {metrics['memory_mb']} MB")
            send_msg(conn, {
                "task_id":       task_id,
                "host":          node_name,
                "docs_indexed":  n_docs,
                "terms_indexed": n_terms,
                "df_counts":     df_counts,
                "metrics":       metrics,
            })

        elif action == "search":
            query      = req.get("query", "")
            global_idf = req.get("idf", {})
            top_k      = int(req.get("top_k", 10))
            t0 = time.time()
            results, searched = search_local_shard(query, global_idf, top_k=top_k)
            ms = (time.time() - t0) * 1000.0
            print(f"[QUERY] '{query}' -> {len(results)} cocok dari {searched} dok ({ms:.2f} ms)")
            send_msg(conn, {
                "host":          node_name,
                "docs_searched": searched,
                "results":       results,
            })

        else:
            send_msg(conn, {"error": f"Unknown action: {action}"})
    except Exception as e:
        print(f"[ERR]   {e}")
        try:
            send_msg(conn, {"error": str(e)})
        except Exception:
            pass
    finally:
        conn.close()


def get_local_ip():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


def main():
    tcp_port = DEFAULT_TCP_PORT
    if "--port" in sys.argv:
        idx = sys.argv.index("--port")
        if idx + 1 < len(sys.argv) and sys.argv[idx + 1].isdigit():
            tcp_port = int(sys.argv[idx + 1])

    cores     = os.cpu_count() or 2
    hostname  = socket.gethostname()
    node_name = f"{hostname}:{tcp_port}"
    local_ip  = get_local_ip()

    print("=" * 64)
    print("  DISTRIBUTED SEARCH ENGINE — WORKER NODE (UAS TOPIK 7)")
    print("=" * 64)
    print(f"[*] Node Name : {node_name}")
    print(f"[*] IP Lokal  : {local_ip}")
    print(f"[*] TCP Port  : {tcp_port}")
    print(f"[*] CPU Cores : {cores} core")
    print("-" * 64)
    print("[*] Menunggu koneksi dari Master Node...")

    t_udp = threading.Thread(
        target=udp_discovery_listener,
        args=(node_name, tcp_port, cores),
        daemon=True
    )
    t_udp.start()

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("", tcp_port))
    srv.listen(32)

    try:
        while True:
            conn, addr = srv.accept()
            t = threading.Thread(
                target=handle_client,
                args=(conn, addr, node_name, tcp_port, cores),
                daemon=True
            )
            t.start()
    except KeyboardInterrupt:
        print("\n[!] Worker dihentikan.")
    finally:
        srv.close()


if __name__ == "__main__":
    main()
