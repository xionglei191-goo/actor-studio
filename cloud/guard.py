"""Verify the Google identity and meter one private Colab training runtime."""
import json
import os
from pathlib import Path
import threading
import time

ACCOUNT="leige2026a@gmail.com"
ALLOWED_ACCOUNTS={"leige2026a@gmail.com","leige.tkr@gmail.com"}
PHASE_CAP=100
TOTAL_CAP=300


def credentials():
    from google.colab import auth
    import google.auth
    from google.auth.transport.requests import AuthorizedSession
    from googleapiclient.discovery import build
    auth.authenticate_user()
    creds,_=google.auth.default()
    identity=build("drive","v3",credentials=creds,cache_discovery=False).about().get(
        fields="user(emailAddress)").execute()["user"]["emailAddress"]
    if identity.casefold() not in ALLOWED_ACCOUNTS:raise RuntimeError("请在指定帐号的 Colab 中打开本笔记本。")
    http=AuthorizedSession(creds)
    return http,identity


def usage(http, account=ACCOUNT):
    response=http.get("https://colab.research.google.com/tun/m/ccu-info",params={"authuser":account},
                      headers={"Accept":"application/json","X-Colab-Client-Agent":"colab-cli"},timeout=15)
    response.raise_for_status()
    raw=response.text
    if raw.startswith(")]}'"):raw=raw[4:].lstrip()
    info=json.loads(raw)
    if isinstance(info,list):return float(info[0]),float(info[1])
    return float(info["currentBalance"]),float(info["consumptionRateHourly"])


def region():
    import requests
    try:
        result=requests.get("http://metadata.google.internal/computeMetadata/v1/instance/zone",
                            headers={"Metadata-Flavor":"Google"},timeout=2)
        if not result.ok:return "unknown"
        return result.text.strip().rsplit("/",1)[-1]
    except requests.RequestException:return "unknown"


def h3_allowed(zone):
    # Positive identification only. These Compute Engine regions are in Taiwan, HK, Japan,
    # Singapore, Indonesia, India, Australia, Canada, Brazil or Chile.
    return zone.rsplit("-",1)[0] in {
        "asia-east1","asia-east2","asia-northeast1","asia-northeast2","asia-southeast1","asia-southeast2",
        "asia-south1","asia-south2","australia-southeast1","australia-southeast2",
        "northamerica-northeast1","northamerica-northeast2","southamerica-east1","southamerica-west1"}


class Meter:
    def __init__(self,http,drive,account=ACCOUNT):
        self.http=http;self.account=account;self.folder=Path(drive)/"meter";self.folder.mkdir(exist_ok=True,parents=True)
        self.file=self.folder/(Path("/proc/sys/kernel/random/boot_id").read_text().strip()+".json")
        self.stop=threading.Event();self._lock=threading.Lock()
        balance,rate=usage(http,self.account)
        self.row=json.loads(self.file.read_text()) if self.file.exists() else {"ccu":0,"balance_start":balance}
        self.row.update(rate=rate,last=time.time(),balance=balance,owner=self.account)
        self.write()

    def write(self):
        tmp=self.file.with_suffix(".tmp");tmp.write_text(json.dumps(self.row));tmp.replace(self.file)

    def tick(self):
        with self._lock:
            return self._tick_locked()

    def _tick_locked(self):
        balance,rate=usage(self.http,self.account);now=time.time()
        self.row["ccu"]+=max(self.row["rate"],rate)*(now-self.row["last"])/3600
        self.row.update(rate=rate,last=now,balance=balance);self.write()
        total=sum(json.loads(p.read_text())["ccu"] for p in self.folder.glob("*.json"))
        # All locally spent phases are zero. Use aggregate account rate as an upper bound.
        if total+rate*90/3600>=min(PHASE_CAP,TOTAL_CAP) or balance<=rate*90/3600:
            raise RuntimeError("已达到本训练阶段的 CCU 保留额度")
        return total

    def start(self):
        from google.colab import runtime
        self.tick()
        def watch():
            while not self.stop.wait(20):
                try:self.tick()
                except Exception:
                    runtime.unassign();return
        threading.Thread(target=watch,daemon=True).start()
