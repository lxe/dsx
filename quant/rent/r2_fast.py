#!/usr/bin/env python3
"""r2_fast.py - Full-pipe parallel hedged byte-range R2 downloader & parallel multipart uploader.

Designed for zero-credential pod execution (presigned URLs only, generated on controller via r2.py)
and full-speed local rehydration from R2.

Subcommands:
  # On controller (uses r2.py credentials locally):
  r2_fast.py presign-get PREFIX OUT_MANIFEST.json [--hours 24]
  r2_fast.py presign-get-key KEY LOCAL_REL SIZE OUT_MANIFEST.json [--hours 24]
  r2_fast.py upload-plan FILE_LIST.json R2_PREFIX OUT_PLAN.json [--part-mb 256] [--hours 24]
  r2_fast.py upload-complete PLAN.json ETAGS_DIR

  # On pod OR locally (NO credentials needed, stdlib only):
  r2_fast.py download MANIFEST.json DEST_DIR [--workers 48] [--chunk-mb 64] [--stall-s 20]
  r2_fast.py upload PLAN.json SRC_ROOT ETAGS_DIR [--workers 24]
"""
import argparse, concurrent.futures, json, os, queue, socket, sys, threading, time, urllib.error, urllib.request


def _import_r2():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import r2
    return r2


# ---------------- Controller helpers ----------------

def cmd_presign_get(a):
    r2 = _import_r2()
    objs = r2.ls(a.prefix)
    pfx = a.prefix.rstrip("/") + "/" if a.prefix and not a.prefix.endswith("/") else a.prefix
    items = []
    for k, sz in objs:
        rel = k[len(pfx):] if pfx and k.startswith(pfx) else k
        if not rel or rel.endswith("/"):
            continue
        items.append({"key": k, "rel": rel, "size": sz, "url": r2.presign("GET", k, a.hours * 3600)})
    json.dump({"prefix": a.prefix, "items": items}, open(a.out, "w"))
    tot = sum(x["size"] for x in items)
    print(f"Presigned {len(items)} objects ({tot / 1e9:.2f} GB) -> {a.out}", flush=True)


def cmd_presign_get_key(a):
    r2 = _import_r2()
    items = [{"key": a.key, "rel": a.rel, "size": a.size, "url": r2.presign("GET", a.key, a.hours * 3600)}]
    json.dump({"prefix": "", "items": items}, open(a.out, "w"))
    print(f"Presigned {a.key} ({a.size / 1e9:.2f} GB) -> {a.out}", flush=True)


def cmd_upload_plan(a):
    """FILE_LIST.json: list of {rel, size}. Skips objects already in R2 with identical size."""
    r2 = _import_r2()
    flist = json.load(open(a.file_list))
    prefix = a.prefix.rstrip("/")
    have = dict(r2.ls(prefix + "/"))
    jobs = []
    skipped = 0
    for idx, item in enumerate(flist):
        rel, sz = item["rel"], int(item["size"])
        key = f"{prefix}/{rel}"
        if have.get(key) == sz:
            skipped += 1
            continue
        if sz <= 64 << 20:
            jobs.append({
                "id": idx, "rel": rel, "key": key, "size": sz, "mode": "single",
                "url": r2.presign("PUT", key, a.hours * 3600),
            })
        else:
            m = r2.mpu_start(key, sz, part_mb=a.part_mb, hours=a.hours)
            jobs.append({
                "id": idx, "rel": rel, "key": key, "size": sz, "mode": "mpu",
                "upload_id": m["upload_id"], "part_size": m["part_size"], "urls": m["urls"],
            })
    json.dump({"prefix": prefix, "jobs": jobs}, open(a.out, "w"))
    tot = sum(j["size"] for j in jobs)
    print(f"Upload plan: {len(jobs)} files ({tot / 1e9:.2f} GB), skipped {skipped} already in R2 -> {a.out}", flush=True)


def cmd_upload_complete(a):
    r2 = _import_r2()
    plan = json.load(open(a.plan))
    done = 0
    for j in plan["jobs"]:
        if j["mode"] != "mpu":
            continue
        ep = os.path.join(a.etags_dir, f"e{j['id']}.json")
        etags = json.load(open(ep))
        r2.mpu_done(j["key"], j["upload_id"], etags)
        done += 1
    print(f"Completed {done} multipart uploads under {plan['prefix']}", flush=True)


# ---------------- Parallel hedged range downloader (pod or local) ----------------

def _download_range(url, fd, start, end, stall_s, cancel_ev):
    """Fetch [start, end] inclusive with per-read stall detection and write via os.pwrite."""
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    want = end - start + 1
    with urllib.request.urlopen(req, timeout=stall_s) as resp:
        if resp.status not in (200, 206):
            raise RuntimeError(f"HTTP {resp.status}")
        off = start
        got = 0
        while got < want:
            if cancel_ev.is_set():
                return False
            buf = resp.read(min(1 << 20, want - got))
            if not buf:
                break
            os.pwrite(fd, buf, off)
            off += len(buf)
            got += len(buf)
        if got != want:
            raise RuntimeError(f"short read {got}/{want}")
        return True


def cmd_download(a):
    man = json.load(open(a.manifest))
    items = man["items"]
    dest = a.dest_dir
    os.makedirs(dest, exist_ok=True)
    chunk_bytes = a.chunk_mb << 20
    stall_s = a.stall_s

    # Pre-size files and build chunk tasks
    tasks = []  # (task_idx, item_idx, start, end)
    fds = {}
    todo_bytes = 0
    skipped = 0
    for i, it in enumerate(items):
        path = os.path.join(dest, it["rel"])
        sz = int(it["size"])
        os.makedirs(os.path.dirname(path), exist_ok=True)
        ok_marker = path + ".r2ok"
        if os.path.exists(path) and os.path.getsize(path) == sz and os.path.exists(ok_marker):
            skipped += 1
            continue
        if sz == 0:
            open(path, "wb").close()
            open(ok_marker, "w").close()
            continue
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
        os.ftruncate(fd, sz)
        fds[i] = (fd, path, sz, ok_marker)
        todo_bytes += sz
        for start in range(0, sz, chunk_bytes):
            end = min(sz - 1, start + chunk_bytes - 1)
            tasks.append((len(tasks), i, start, end))

    if not tasks:
        print(f"All {len(items)} files already present and verified in {dest}", flush=True)
        return

    print(
        f"Hydrating {len(fds)} files ({todo_bytes / 1e9:.2f} GB, {len(tasks)} ranges x {a.chunk_mb} MiB, "
        f"skipped {skipped}) with {a.workers} workers...",
        flush=True,
    )

    t0 = time.time()
    lock = threading.Lock()
    done_chunks = set()
    inflight = {}  # tid -> (start_time, cancel_ev, attempts)
    rem_chunks_per_file = {}
    for tid, i, s, e in tasks:
        rem_chunks_per_file[i] = rem_chunks_per_file.get(i, 0) + 1

    work_q = queue.Queue()
    for t in tasks:
        work_q.put(t)

    bytes_done = [0]
    last_log = [t0]
    errors = []
    chunk_times = []

    def mark_done(tid, i, nbytes, dt):
        with lock:
            if tid in done_chunks:
                return False
            done_chunks.add(tid)
            if tid in inflight:
                inflight[tid][1].set()
                del inflight[tid]
            bytes_done[0] += nbytes
            chunk_times.append(dt)
            rem_chunks_per_file[i] -= 1
            if rem_chunks_per_file[i] == 0:
                fd, path, sz, ok_marker = fds[i]
                os.close(fd)
                assert os.path.getsize(path) == sz, f"size mismatch {path}"
                open(ok_marker, "w").close()
            now = time.time()
            if now - last_log[0] >= 5.0 or len(done_chunks) == len(tasks):
                el = max(now - t0, 1e-3)
                mbps = bytes_done[0] / (1e6 * el)
                pct = 100.0 * bytes_done[0] / max(todo_bytes, 1)
                print(
                    f"  [{el:5.0f}s] {bytes_done[0]/1e9:6.2f}/{todo_bytes/1e9:.2f} GB ({pct:5.1f}%) "
                    f"avg {mbps:6.1f} MB/s  chunks {len(done_chunks)}/{len(tasks)}",
                    flush=True,
                )
                last_log[0] = now
            return True

    def pick_hedge():
        with lock:
            if not inflight:
                return None
            now = time.time()
            med = sorted(chunk_times)[len(chunk_times) // 2] if len(chunk_times) >= 8 else 6.0
            thresh = max(12.0, min(25.0, 3.5 * med))
            oldest = None
            for tid, (ts, cev, att) in inflight.items():
                if tid not in done_chunks and (now - ts) >= thresh and att < 3:
                    if oldest is None or ts < oldest[0]:
                        oldest = (ts, tid)
            if oldest is None:
                return None
            tid = oldest[1]
            ts, cev, att = inflight[tid]
            inflight[tid] = (now, cev, att + 1)
            return tasks[tid]

    def worker():
        while True:
            if errors:
                return
            try:
                t = work_q.get_nowait()
            except queue.Empty:
                with lock:
                    if len(done_chunks) >= len(tasks):
                        return
                t = pick_hedge()
                if t is None:
                    time.sleep(0.25)
                    continue
            tid, i, start, end = t
            with lock:
                if tid in done_chunks:
                    continue
                if tid not in inflight:
                    inflight[tid] = (time.time(), threading.Event(), 1)
                cancel_ev = inflight[tid][1]
            fd = fds[i][0]
            url = items[i]["url"]
            ok = False
            for retry in range(8):
                if cancel_ev.is_set():
                    ok = True
                    break
                ts = time.time()
                try:
                    if _download_range(url, fd, start, end, stall_s, cancel_ev):
                        mark_done(tid, i, end - start + 1, time.time() - ts)
                    ok = True
                    break
                except Exception as e:
                    if cancel_ev.is_set():
                        ok = True
                        break
                    time.sleep(min(2.0 * (retry + 1), 10.0))
            if not ok:
                with lock:
                    if tid not in done_chunks:
                        errors.append(f"failed {items[i]['rel']} [{start}-{end}]")
                return

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(a.workers)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()

    if errors:
        sys.exit("Download errors: " + "; ".join(errors[:5]))
    el = max(time.time() - t0, 1e-3)
    print(f"DONE: {todo_bytes / 1e9:.2f} GB in {el:.1f}s ({todo_bytes / (1e6 * el):.1f} MB/s)", flush=True)


# ---------------- Parallel multipart uploader (pod or local) ----------------

def _put_slice(url, path, offset, length):
    for retry in range(10):
        try:
            with open(path, "rb") as f:
                f.seek(offset)
                data = f.read(length)
            req = urllib.request.Request(url, data=data, method="PUT", headers={"Content-Length": str(len(data))})
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.headers["ETag"].strip('"')
        except Exception as e:
            if retry == 9:
                raise
            time.sleep(min(2.0 * (retry + 1), 15.0))


def cmd_upload(a):
    plan = json.load(open(a.plan))
    jobs = plan["jobs"]
    os.makedirs(a.etags_dir, exist_ok=True)
    tot_bytes = sum(j["size"] for j in jobs)
    t0 = time.time()
    bytes_done = [0]
    lock = threading.Lock()
    last_log = [t0]

    print(f"Uploading {len(jobs)} files ({tot_bytes / 1e9:.2f} GB) with {a.workers} parallel part workers...", flush=True)

    # Flatten all parts across all files so every worker stays busy even on small tails
    etags_map = {}
    part_tasks = []
    for j in jobs:
        path = os.path.join(a.src_root, j["rel"])
        if j["mode"] == "single":
            part_tasks.append((j["id"], 0, j["url"], path, 0, j["size"], False))
        else:
            etags_map[j["id"]] = [None] * len(j["urls"])
            ps = j["part_size"]
            for pi, u in enumerate(j["urls"]):
                off = pi * ps
                ln = min(ps, j["size"] - off)
                part_tasks.append((j["id"], pi, u, path, off, ln, True))

    def run_part(pt):
        jid, pi, u, path, off, ln, is_mpu = pt
        et = _put_slice(u, path, off, ln)
        with lock:
            if is_mpu:
                etags_map[jid][pi] = et
            bytes_done[0] += ln
            now = time.time()
            if now - last_log[0] >= 5.0 or bytes_done[0] >= tot_bytes:
                el = max(now - t0, 1e-3)
                print(
                    f"  [{el:5.0f}s] {bytes_done[0]/1e9:6.2f}/{tot_bytes/1e9:.2f} GB "
                    f"({100.0*bytes_done[0]/max(tot_bytes,1):5.1f}%) avg {bytes_done[0]/(1e6*el):6.1f} MB/s",
                    flush=True,
                )
                last_log[0] = now

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
        futs = [ex.submit(run_part, pt) for pt in part_tasks]
        for f in concurrent.futures.as_completed(futs):
            f.result()

    for jid, etags in etags_map.items():
        assert all(e is not None for e in etags), f"missing etag in job {jid}"
        json.dump(etags, open(os.path.join(a.etags_dir, f"e{jid}.json"), "w"))
    el = max(time.time() - t0, 1e-3)
    print(f"UPLOADED {tot_bytes / 1e9:.2f} GB in {el:.1f}s ({tot_bytes / (1e6 * el):.1f} MB/s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    q = s.add_parser("presign-get")
    q.add_argument("prefix"); q.add_argument("out"); q.add_argument("--hours", type=float, default=24)
    q = s.add_parser("presign-get-key")
    q.add_argument("key"); q.add_argument("rel"); q.add_argument("size", type=int); q.add_argument("out"); q.add_argument("--hours", type=float, default=24)
    q = s.add_parser("upload-plan")
    q.add_argument("file_list"); q.add_argument("prefix"); q.add_argument("out"); q.add_argument("--part-mb", type=int, default=256); q.add_argument("--hours", type=float, default=24)
    q = s.add_parser("upload-complete")
    q.add_argument("plan"); q.add_argument("etags_dir")
    q = s.add_parser("download")
    q.add_argument("manifest"); q.add_argument("dest_dir"); q.add_argument("--workers", type=int, default=48); q.add_argument("--chunk-mb", type=int, default=64); q.add_argument("--stall-s", type=float, default=20.0)
    q = s.add_parser("upload")
    q.add_argument("plan"); q.add_argument("src_root"); q.add_argument("etags_dir"); q.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    {
        "presign-get": cmd_presign_get,
        "presign-get-key": cmd_presign_get_key,
        "upload-plan": cmd_upload_plan,
        "upload-complete": cmd_upload_complete,
        "download": cmd_download,
        "upload": cmd_upload,
    }[a.cmd](a)


if __name__ == "__main__":
    main()
