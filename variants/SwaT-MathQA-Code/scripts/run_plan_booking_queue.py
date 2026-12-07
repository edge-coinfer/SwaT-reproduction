"""CPU supervisor for the M3 continuation experiment on node 133, resource 2."""

import argparse
import fcntl
import json
import math
import os
import signal
import subprocess as sp
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from booking_process_guard import identity, members, signal_members
import t2t_prompt_followup as followup


SCRIPTS = Path(__file__).resolve().parent
BASE = SCRIPTS.parent
WORK = BASE.parent
TRAIN = BASE / "outputs/m3_plan_continuation_v1"
ALIGNED = False
MIXED = False
AIME = False
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aligned-t2t", action="store_true", help="Run the aligned HumanEval experiment and conditional continuation.")
    parser.add_argument("--mixed-kv", action="store_true", help="Run bidirectional HumanEval KV patching.")
    parser.add_argument("--aime", action="store_true", help="Run the AIME Phase-2 retraining and paired P4 evaluation.")
    args = parser.parse_args()
    AIME = args.aime
    ALIGNED, MIXED = args.aligned_t2t, args.mixed_kv
    if sum((ALIGNED,MIXED,AIME))>1:
        parser.error("Select a single experiment")
MANAGED = ALIGNED or MIXED or AIME
EVAL = BASE / "evaluations" / ("m3_t2t_prompts_kv_v1" if ALIGNED else "m3_plan_continuation_v1")
Q = (EVAL if ALIGNED else TRAIN) / "queue"
CLIENT = WORK / "gpu-reserve.py"
PY = WORK / "SwaTReproduction/env3.10/bin/python"
SYS = "/usr/bin/python3"
GPU = "GPU-df73fd69-fe53-fbe1-54eb-d824ebe66761"
LOCAL = ZoneInfo("Asia/Singapore")
SHARDS = 3
COUNTS = {"humaneval": 164} if ALIGNED else {"humaneval": 164, "gsm8k": 1319, "hotpotqa": 5918}
PURPOSE = ("M3 HumanEval P4: T2T prompt alignment, three SwaT KV conditions" if ALIGNED
           else "M3 SwaT matched training/evaluation continuation")
BOOKING_KEY = "swat-m3-t2t-prompts-v1" if ALIGNED else "swat-m3-v1"
EVALUATOR = SCRIPTS / ("evaluate_t2t_prompts_kv.py" if ALIGNED else "evaluate_plan_continuations.py")
CRON_TAG = "lewis-swat-m3-t2t-prompts-v1" if ALIGNED else "lewis-swat-m3-continuation-v1"
CRON_ARGS = " --aligned-t2t" if ALIGNED else ""
CRON_LINE = f"* * * * * {SYS} {Path(__file__).resolve()}{CRON_ARGS} >> {Q/'manager.log'} 2>&1 # {CRON_TAG}"

if MIXED:
    EVAL = BASE / "evaluations/m3_humaneval_mixed_kv_v1"
    Q = EVAL / "queue"
    EVALUATOR = SCRIPTS / "evaluate_mixed_kv.py"
    COUNTS = {"humaneval": 164}
    PURPOSE = "M3 HumanEval P4 bidirectional local KV patching on PRO 6000"
    BOOKING_KEY = "swat-m3-mixed-kv-v1"
    CRON_TAG = "lewis-swat-m3-mixed-kv-v1"
    CRON_LINE = f"* * * * * {SYS} {Path(__file__).resolve()} --mixed-kv >> {Q/'manager.log'} 2>&1 # {CRON_TAG}"

if AIME:
    TRAIN = BASE / "outputs/m3_aime_p4_v1"
    EVAL = BASE / "evaluations/m3_aime_p4_v1"
    Q = EVAL / "queue"
    EVALUATOR = SCRIPTS / "evaluate_aime.py"
    COUNTS = {"aime": 120}
    PURPOSE = "M3 AIME full Phase-2 retraining and paired P4 evaluation"
    BOOKING_KEY = "swat-m3-aime-p4-v1"
    CRON_TAG = "lewis-swat-m3-aime-p4-v1"
    CRON_LINE = f"* * * * * {SYS} {Path(__file__).resolve()} --aime >> {Q/'manager.log'} 2>&1 # {CRON_TAG}"


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def local(t):
    return datetime.fromtimestamp(t, LOCAL).isoformat(timespec="seconds")


def epoch(t):
    return datetime.fromisoformat(t).timestamp()


def event(action, **data):
    with (Q/"events.jsonl").open("a") as f:
        print(json.dumps(dict(time=local(time.time()), action=action, **data), ensure_ascii=False), file=f)


def api(*args):
    try:
        result = sp.run([SYS, CLIENT, *map(str, args)], text=True, capture_output=True, timeout=15)
    except sp.TimeoutExpired:
        return {"ok": False, "code": "timeout"}
    return json.loads(result.stderr if result.returncode else result.stdout)


def booking(payload):
    item = payload.get("reservation", payload)
    if item["resource_ids"] != [2] or item["share_count"] != 1 or item["user_id"] != 3:
        raise ValueError("Unexpected booking owner, resource or share count")
    return dict(id=item["id"], start=epoch(item["starts_at"]), end=epoch(item["ends_at"]))


def environment(visible):
    return dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=visible,
                HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                HF_DATASETS_CACHE=str(WORK/"SwaTReproduction/datasets/hf_datasets"), OMP_NUM_THREADS="3",
                MKL_NUM_THREADS="3", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")


def scan_progress(root=None):
    root = EVAL if root is None else root
    indices = {ds:{int(p.stem) for p in (root/ds).glob("*.json") if p.stem.isdecimal()} for ds in COUNTS}
    complete = {s for s in range(SHARDS) if all(all(i in indices[ds] for i in range(s,n,SHARDS))
                                                for ds,n in COUNTS.items())}
    return {ds:len(ids) for ds,ids in indices.items()}, complete


class Queue:
    def __init__(self):
        self.path = Q/"ledger.json"
        if self.path.exists():
            self.state = read(self.path)
        elif MANAGED:
            self.state = dict(slots=[booking(read(Q/"initial_booking.json"))], jobs=[])
            self.commit()
        else:
            old = booking(api("show",295))
            initial = read(Q/"initial_guard.json")
            old["end"] = min(old["end"], initial["end"])
            jobs = [dict(initial, role="train")]
            if (Q/"smoke_job.json").exists():
                jobs.append(read(Q/"smoke_job.json"))
            self.state = dict(slots=[old, booking(read(Q/"next_booking.json"))], jobs=jobs)
            self.commit()
        self.children = {}
        self.next_calendar_check = 0

    def commit(self):
        save(self.path, self.state)

    def status(self, phase, slot=None, **values):
        if AIME:
            latest=TRAIN/"latest.json"
            save(Q/"status.json",dict(updated_at=local(time.time()),phase=phase,
                 reservation_id=slot["id"] if slot else None, end=local(slot["end"]) if slot else None,
                 checkpoint_step=read(latest)["step"] if latest.exists() else 0,
                 reference_rows=sum(1 for p in (EVAL/"reference").glob("*.json") if p.stem.isdecimal()),
                 target_steps=24000, active_roles=[j["role"] for j in self.state["jobs"] if not j.get("stopped")],
                 upcoming=[s["id"] for s in self.state["slots"] if not s.get("closed") and s["start"]>time.time()],**values))
            return
        if MIXED:
            save(Q/"status.json", dict(updated_at=local(time.time()), phase=phase,
                 reservation_id=slot["id"] if slot else None,
                 upcoming=[s["id"] for s in self.state["slots"] if not s.get("closed") and s["start"]>time.time()],
                 short_plan_rows=sum(p.stem.isdecimal() for p in (EVAL/"short").glob("*.json")),
                 active_sessions=[j["sid"] for j in self.state["jobs"] if not j.get("stopped")], **values))
            return
        training = read(TRAIN/"status.json")
        if ALIGNED:
            values["baseline"] = dict(passed=followup.BASELINE, tasks=followup.TOTAL,
                                      train_if="all three first-round conditions below baseline")
            decision=Q/"baseline_decision.json"
            values["first_round_decision"]=read(decision) if decision.exists() else None
            status=followup.TRAINING/"status.json"
            values["aligned_training"]=read(status) if status.exists() else None
        save(Q/"status.json", dict(updated_at=local(time.time()), manager_pid=os.getpid(), phase=phase,
             reservation_id=slot["id"] if slot else None, end=local(slot["end"]) if slot else None,
             upcoming=[dict(id=s["id"], start=local(s["start"]), end=local(s["end"])) for s in self.state["slots"]
                       if not s.get("closed") and s["start"]>time.time()],
             checkpoint_selection=training.get("selected",{}).get("step"),
             training=("conditional_prompt_continuation" if ALIGNED else
                       dict(state=training["state"],step=training["step"],target=training["target"])),
             active_sessions=[dict(role=j["role"],pid=j["sid"],booking=j["booking"]) for j in self.state["jobs"]
                              if not j.get("stopped")], **values))

    def launch(self, slot, role, args):
        history = [j for j in self.state["jobs"] if j["booking"]==slot["id"] and j["role"]==role]
        if history:
            # A transitory worker failure can be retried. Back off repeated exits.
            delay = min(300, 10 * 2**min(5,len(history)-1))
            if time.time() < history[-1].get("stopped",0) + delay:
                return
        tag = f'{slot["id"]}_{role}_{len(history)+1}'
        with (Q/(tag+".log")).open("ab") as log:
            p = sp.Popen([SYS, SCRIPTS/"guarded_plan_job.py", str(slot["end"]), Q/"guards.log", PY, "-u", *args],
                         start_new_session=True, cwd=WORK, env=environment(GPU),
                         stdin=sp.DEVNULL, stdout=log, stderr=log)
        j = dict(booking=slot["id"],role=role,sid=p.pid,ticks=identity(p.pid)[2],end=slot["end"],log=tag+".log")
        self.state["jobs"].append(j)
        self.children[p.pid]=p
        self.commit()
        event("launched", **j)

    def refresh_jobs(self):
        for j in self.state["jobs"]:
            if j.get("stopped"):
                continue
            p = self.children.get(j["sid"])
            if p:
                p.poll()
            live = members(j["sid"],j["ticks"])
            if live:
                # Retain GPU-capable process identities for the release check, including
                # the Python child of the pre-existing bash training session.
                known = set(map(tuple,j.get("seen",[])))
                updated = known | set(live)
                if updated != known:
                    j["seen"]=sorted(updated)
                    self.commit()
                continue
            j["stopped"]=time.time()
            j["exit_code"]=p.returncode if p else None
            event("session_exited",role=j["role"],booking=j["booking"],pid=j["sid"],exit_code=j["exit_code"])
            self.children.pop(j["sid"],None)
            self.commit()

    def close(self, slot, reason):
        jobs = [j for j in self.state["jobs"] if j["booking"]==slot["id"]]
        if any(not j.get("stopped") for j in jobs):
            return False
        # Check this GPU only. Never signal anyone else's GPU job.
        smi = sp.run(["nvidia-smi","-i",GPU,"--query-compute-apps=pid","--format=csv,noheader,nounits"],
                     text=True,capture_output=True,timeout=10)
        if smi.returncode:
            raise RuntimeError(smi.stderr.strip())
        gpu_pids={int(p) for p in smi.stdout.splitlines() if p.strip().isdecimal()}
        known = {(p,t) for j in jobs for p,t in j.get("seen",[[j["sid"],j["ticks"]]])}
        for pid,ticks in known:
            if pid in gpu_pids:
                info=identity(pid)
                if not info or info[2]==ticks:
                    return False
        details=api("show",slot["id"])
        if "reservation" not in details:
            return False
        official=details["reservation"]
        booking(official)
        if official["status"]=="active" and epoch(details["server_time"]) < epoch(official["ends_at"]):
            result=api("cancel",slot["id"],"--if-version",official["version"],"--reason",reason)
            if result.get("ok") is False:
                event("release_retry",booking=slot["id"],response=result)
                return False
        slot["closed"]=local(time.time())
        event("released",booking=slot["id"],reason=reason,registered_gpu_processes_remaining=0)
        self.commit()
        return True

    def reserve_next(self, earliest):
        cursor=self.state.get("search",{})
        now=time.time()
        if now < cursor.get("retry_after",0):
            return
        floor=math.ceil((max(now+5,earliest))/1200)*1200
        start=cursor["start"] if cursor.get("pending") else max(floor,cursor.get("start",floor))
        minutes=cursor.get("minutes",180) if start==cursor.get("start") else 180
        request_key=str(uuid.uuid5(uuid.NAMESPACE_URL,f"{BOOKING_KEY}/133/2/{start}/{minutes}"))
        result=api("request",request_key) if cursor.get("pending") else {}
        if "reservation" not in result:
            self.state["search"]=dict(start=start,minutes=minutes,pending=True)
            self.commit()
            result=api("create","--resource",2,"--start",local(start),"--minutes",minutes,
                       "--share-count",1,"--purpose",PURPOSE,"--request-id",request_key)
        if result.get("ok") is not False:
            new=booking(result)
            if not any(s["id"]==new["id"] for s in self.state["slots"]):
                self.state["slots"].append(new)
            self.state.pop("search",None)
            event("reserved",id=new["id"],start=local(new["start"]),end=local(new["end"]))
        else:
            detail=result.get("detail")
            conflicts=detail.get("conflicts") if isinstance(detail,dict) else None
            if conflicts:
                times=[epoch(c["at"]) for c in conflicts if isinstance(c,dict) and c.get("at")]
                if times:
                    free_minutes=int((min(times)-start)//1200)*20
                    if 20<=free_minutes<minutes:
                        minutes=free_minutes
                    else:
                        start+=1200
                        minutes=180
                elif minutes>20:
                    minutes=20
                else:
                    start+=1200
                    minutes=180
                wait=1
            elif minutes>20 and any(word in str(detail).lower() for word in ("quota","配额","额度")):
                minutes-=20
                wait=1
            else:
                wait=300
                event("booking_retry", start=local(start), minutes=minutes, response=result)
            uncertain=result.get("code") in ("connection_error","timeout") or (result.get("status") or 0)>=500
            self.state["search"]=dict(start=start,minutes=minutes,retry_after=now+wait,pending=uncertain)
        self.commit()

    def refresh_future_bookings(self, now):
        if now < self.next_calendar_check:
            return
        self.next_calendar_check = now + 60
        for slot in self.state["slots"]:
            if slot.get("closed") or slot.get("revoked") or slot["start"] <= now:
                continue
            response = api("show", slot["id"])
            official = response.get("reservation")
            if not official:
                continue
            if official["status"] != "active":
                slot["revoked"] = True
                self.commit()
                continue
            updated = booking(official)
            if (updated["start"],updated["end"]) != (slot["start"],slot["end"]):
                slot.update(updated)
                self.commit()
                event("booking_time_updated", id=slot["id"], start=local(slot["start"]), end=local(slot["end"]))

    def tick(self):
        self.refresh_jobs()
        now=time.time()
        if MANAGED:
            self.refresh_future_bookings(now)
        stage="first"
        result_root, evaluator=EVAL,EVALUATOR
        rows,done=scan_progress(result_root)
        slots=[s for s in self.state["slots"] if not s.get("closed")]
        if ALIGNED and (EVAL/"summary.json").is_file():
            if len(done)!=SHARDS:
                raise RuntimeError("First-round summary has missing task records")
            if followup.decision(EVAL)["needs_training"]:
                stage="aligned_training"
                result_root=followup.RETEST
                evaluator=SCRIPTS/"retest_t2t_prompt_continuations.py"
                rows,done=scan_progress(result_root)
                status=followup.TRAINING/"status.json"
                if status.is_file() and read(status)["state"]=="completed":
                    selected=read(followup.TRAINING/"selected.json")
                    if selected!=read(status)["selected"] or selected["step"]<=0:
                        raise ValueError("Unverified aligned checkpoint selection")
                    stage="retest"
        if stage!="aligned_training" and (result_root/"summary.json").is_file():
            if len(done)!=SHARDS:
                raise RuntimeError("Missing records for a previously summarized evaluation")
            if MIXED:
                summary = read(result_root/"summary.json")
                if summary["manifest"] != followup.digest(read(result_root/"manifest.json")) or summary["phases"]["aligned"]["tasks"]!=164 or summary["phases"]["short"]["tasks"]!=45:
                    raise ValueError("Incomplete mixed KV results")
            if stage=="retest":
                summary=read(result_root/"summary.json")
                followup.scores(summary,followup.RETEST_GROUPS)
                if summary["manifest"]!=followup.digest(read(result_root/"manifest.json")):
                    raise ValueError("Unverified retest summary")
            for s in slots:
                self.close(s,"All matched training and evaluation records verified")
            finished=all(s.get("closed") for s in self.state["slots"])
            self.status("completed" if finished else "releasing",evaluation=rows)
            return 0 if finished else 5
        if stage!="aligned_training" and len(done)==SHARDS and not any(not j.get("stopped") for j in self.state["jobs"]):
            self.status("validating_results",evaluation=rows)
            with (Q/"summary.log").open("ab") as log:
                sp.run([PY,"-u",evaluator,"--summarize"],
                       cwd=WORK,env=environment(""),stdout=log,stderr=log,check=True,timeout=300)
            return 1
        for s in slots:
            if now>=s["end"] or s.get("revoked"):
                for j in self.state["jobs"]:
                    if j["booking"]==s["id"] and not j.get("stopped"):
                        signal_members(j["sid"],j["ticks"],signal.SIGKILL)
                self.close(s,"Booking ended or revoked; continuation handled separately")
        slots=[s for s in self.state["slots"] if not s.get("closed") and not s.get("revoked") and s["end"]>now]
        active=next((s for s in slots if s["start"]<=now),None)
        future=[s for s in slots if s["start"]>now]
        if not future and (not active or active["end"]-now<=1200):
            earliest=active["end"] if active else max(s["start"] for s in self.state["slots"])
            self.reserve_next(earliest)
        if not active:
            self.status("waiting_for_reservation",evaluation=rows)
            return 10
        ready=api("check",active["id"],"--node","133","--linux-user","lewis")
        if not ready.get("ready"):
            if ready.get("code") in {"inactive_booking","binding_mismatch","resource_unavailable","not_started"}:
                for j in self.state["jobs"]:
                    if j["booking"]==active["id"] and not j.get("stopped"):
                        signal_members(j["sid"],j["ticks"],signal.SIGTERM)
                if ready["code"]=="inactive_booking":
                    active["revoked"]=True
                    self.commit()
            self.status("reservation_check_pending",active,evaluation=rows,detail=ready)
            return 5
        if ready["cuda_visible_devices"]!=GPU or ready["share_count"]!=1 or ready["reservation_id"]!=active["id"]:
            active["revoked"]=True
            self.commit()
            raise RuntimeError("Reservation no longer covers the dedicated PRO 6000")
        checked_end=epoch(ready["ends_at"])
        if MANAGED and checked_end>active["end"]:
            active["end"]=checked_end
            self.commit()
        end=min(active["end"],checked_end)
        if end<active["end"]:
            active["end"]=end
            self.commit()
            for j in self.state["jobs"]:
                if j["booking"]==active["id"] and not j.get("stopped"):
                    with (Q/"guards.log").open("ab") as log:
                        sp.Popen([SYS,SCRIPTS/"booking_process_guard.py",str(j["sid"]),str(j["ticks"]),str(end)],
                                 stdin=sp.DEVNULL,stdout=log,stderr=log,start_new_session=True)
        live_roles={j["role"] for j in self.state["jobs"] if not j.get("stopped") and j["booking"]==active["id"]}
        left=end-time.time()
        if left<=180:
            if left<=75:
                for j in self.state["jobs"]:
                    if j["booking"]==active["id"] and not j.get("stopped"):
                        signal_members(j["sid"],j["ticks"],signal.SIGKILL if left<=45 else signal.SIGTERM)
            if not live_roles and not MANAGED:
                self.close(active,"Stopped at a saved boundary before the end of the slot")
            self.status("draining",active,evaluation=rows)
            return 4
        if AIME:
            trained=(TRAIN/"completed.json").is_file()
            refs=sum(1 for p in (EVAL/"reference").glob("*.json") if p.stem.isdecimal())
            if not trained and "aime_train" not in live_roles:
                self.launch(active,"aime_train",[SCRIPTS/"train_aime.py"])
            if refs<COUNTS["aime"] and "aime_reference" not in live_roles and (EVAL/"verified-inputs.json").is_file():
                self.launch(active,"aime_reference",[EVALUATOR,"--reference","--end",str(end)])
            if not trained or refs<COUNTS["aime"] or "aime_reference" in live_roles:
                self.status("training" if not trained else "reference_evaluation",active,evaluation=rows)
                return 15
        training={} if (MIXED or AIME) else read(TRAIN/"status.json")
        if stage=="aligned_training":
            if not live_roles:
                self.launch(active,"aligned_train",[SCRIPTS/"train_t2t_prompt_continuations.py","--end",str(end)])
            self.status("aligned_training",active,evaluation=rows)
            return 15
        if MANAGED or (training["state"]=="completed" and (TRAIN/"selected.json").is_file()):
            if not {"train","aligned_train","aime_train"} & live_roles:
                for shard in sorted(set(range(SHARDS))-done):
                    role=f"retest_{shard}" if stage=="retest" else f"eval_{shard}"
                    if role not in live_roles:
                        self.launch(active,role,[evaluator,"--shard",str(shard),
                                               "--shards",str(SHARDS),"--end",str(end)])
            self.status("aligned_retest" if stage=="retest" else "evaluation",active,evaluation=rows)
        else:
            if "train" not in live_roles:
                self.launch(active,"train",[SCRIPTS/"train_plan_continuations.py","--booking-end",local(end)])
            self.status("training",active,evaluation=rows)
        return 15


def main():
    Q.mkdir(exist_ok=True,parents=True)
    with (Q/"manager.lock").open("a+") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        queue=Queue()
        event("manager_started",pid=os.getpid())
        while True:
            try:
                delay=queue.tick()
                if not delay:
                    current=sp.run(["crontab","-l"],capture_output=True,text=True)
                    if current.returncode==0 and CRON_LINE in current.stdout.splitlines():
                        updated="".join(line for line in current.stdout.splitlines(keepends=True)
                                        if line.rstrip("\r\n")!=CRON_LINE)
                        if sp.check_output(["crontab","-l"],text=True)==current.stdout:
                            sp.run(["crontab","-"],input=updated,text=True,check=True)
                    return
            except Exception as exc:
                traceback.print_exc()
                event("manager_retry",error=repr(exc))
                delay=15
            time.sleep(delay)


if __name__=="__main__":
    main()
