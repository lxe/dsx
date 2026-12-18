#!/usr/bin/env python3
"""vast.py - rent, ssh, copy, and destroy Vast.ai GPU instances (stdlib only).

API key from VAST_API_KEY or ~/.vast-api-key (stays on this machine).
SSH key from ~/.ssh/id_ed25519.pub.

  vast.py up STATE OFFER_ID [--image IMAGE] [--disk GB] [--label NAME] [--wait 240]
  vast.py down STATE
  vast.py status STATE
  vast.py ssh STATE CMD...          (also: -put SRC... DEST, -get SRC DEST)
"""
import argparse, json, os, subprocess, sys, time, urllib.error, urllib.request

API = "https://console.vast.ai/api/v0"
SSH = [
    "-o", "StrictHostKeyChecking=no",
    "-o", "UserKnownHostsFile=/dev/null",
    "-o", "LogLevel=ERROR",
    "-o", "ConnectTimeout=15",
    "-o", "ServerAliveInterval=30",
]


def api_key():
    if os.environ.get("VAST_API_KEY"):
        return os.environ["VAST_API_KEY"].strip()
    return open(os.path.expanduser("~/.vast-api-key")).read().strip()


def call(method, path, body=None):
    url = API + path
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        url,
        method=method,
        data=data,
        headers={
            "Authorization": f"Bearer {api_key()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "dsx-vast/0.1",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf-8", "replace")
        sys.exit(f"Vast API {method} {path} -> HTTP {e.code}: {msg[:400]}")


def get_instance(iid):
    res = call("GET", f"/instances/{iid}/")
    return res.get("instances", res)


def ssh_target(inst):
    # Prefer direct public_ipaddr + mapped 22/tcp port when available, else ssh_host/ssh_port proxy
    ports = inst.get("ports") or {}
    pub_ip = inst.get("public_ipaddr")
    if pub_ip and "22/tcp" in ports and ports["22/tcp"]:
        hp = ports["22/tcp"][0].get("HostPort")
        if hp:
            return pub_ip, int(hp)
    sh, sp = inst.get("ssh_host"), inst.get("ssh_port")
    if sh and sp:
        return sh, int(sp)
    return None, None


def up(a):
    pub = open(os.path.expanduser("~/.ssh/id_ed25519.pub")).read().strip()
    body = {
        "client_id": "me",
        "image": a.image,
        "disk": a.disk,
        "label": a.label,
        "runtype": "ssh_direc ssh_proxy",
        "ssh": True,
        "direct": True,
        "onstart": f"mkdir -p /root/.ssh && chmod 700 /root/.ssh && grep -qF '{pub}' /root/.ssh/authorized_keys 2>/dev/null || echo '{pub}' >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys",
    }
    res = call("PUT", f"/asks/{a.offer_id}/", body)
    iid = res.get("new_contract")
    if not iid:
        sys.exit(f"Failed to rent offer {a.offer_id}: {res}")
    t0 = time.time()
    print(f"Rented Vast instance {iid} from offer {a.offer_id}; waiting for SSH...", flush=True)
    # Also attach SSH key via API
    try:
        call("POST", f"/instances/{iid}/ssh/", {"ssh_key": pub})
    except SystemExit:
        pass
    while time.time() - t0 < a.wait:
        inst = get_instance(iid)
        status = inst.get("actual_status") or inst.get("cur_state")
        ip, port = ssh_target(inst)
        if status == "running" and ip and port:
            r = subprocess.run(["ssh", *SSH, "-p", str(port), f"root@{ip}", "echo OK"], capture_output=True, text=True)
            if r.returncode == 0 and "OK" in r.stdout:
                st = {
                    "id": iid,
                    "offer_id": a.offer_id,
                    "ip": ip,
                    "port": port,
                    "ssh_host": inst.get("ssh_host"),
                    "ssh_port": inst.get("ssh_port"),
                    "gpu": inst.get("gpu_name"),
                    "num_gpus": inst.get("num_gpus"),
                    "dph": inst.get("dph_total"),
                    "started": t0,
                }
                os.makedirs(os.path.dirname(os.path.abspath(a.state)), exist_ok=True)
                json.dump(st, open(a.state, "w"), indent=2)
                print(
                    f"READY {iid}: {st['num_gpus']}x {st['gpu']} ${st['dph']}/h  "
                    f"ssh -p {port} root@{ip}  ({time.time() - t0:.0f}s)",
                    flush=True,
                )
                return
        print(f"  [{time.time() - t0:3.0f}s] status={status} ip={ip} port={port}", flush=True)
        time.sleep(6)
    print(f"Timed out waiting for SSH on {iid}; destroying instance...", flush=True)
    call("DELETE", f"/instances/{iid}/")
    sys.exit(1)


def down(a):
    st = json.load(open(a.state))
    call("DELETE", f"/instances/{st['id']}/")
    h = (time.time() - st["started"]) / 3600.0
    print(f"Destroyed Vast instance {st['id']} after {h:.2f}h (~${h * float(st.get('dph') or 0):.2f})", flush=True)


def status(a):
    st = json.load(open(a.state))
    inst = get_instance(st["id"])
    h = (time.time() - st["started"]) / 3600.0
    print(
        f"id={st['id']} status={inst.get('actual_status')} {inst.get('num_gpus')}x{inst.get('gpu_name')} "
        f"${inst.get('dph_total')}/h elapsed={h:.2f}h (~${h * float(inst.get('dph_total') or 0):.2f}) "
        f"ssh=root@{st['ip']}:{st['port']}",
        flush=True,
    )


def ssh(a):
    st = json.load(open(a.state))
    ip, port = st["ip"], str(st["port"])
    c = a.cmd
    if c and c[0] == "-put":
        os.execvp("scp", ["scp", "-q", *SSH, "-P", port, *c[1:-1], f"root@{ip}:{c[-1]}"])
    if c and c[0] == "-get":
        os.execvp("scp", ["scp", "-q", "-r", *SSH, "-P", port, f"root@{ip}:{c[1]}", c[2]])
    os.execvp("ssh", ["ssh", "-n", *SSH, "-p", port, f"root@{ip}", *c])


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd_", required=True)
    q = s.add_parser("up")
    q.add_argument("state")
    q.add_argument("offer_id", type=int)
    q.add_argument("--image", default="pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel")
    q.add_argument("--disk", type=int, default=1200)
    q.add_argument("--label", default="dsx-1214")
    q.add_argument("--wait", type=int, default=300)
    q = s.add_parser("down")
    q.add_argument("state")
    q = s.add_parser("status")
    q.add_argument("state")
    q = s.add_parser("ssh")
    q.add_argument("state")
    q.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    {"up": up, "down": down, "status": status, "ssh": ssh}[a.cmd_](a)


if __name__ == "__main__":
    main()
