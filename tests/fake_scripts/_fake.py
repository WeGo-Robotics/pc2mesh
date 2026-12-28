"""가짜 번호 스크립트가 같이 쓰는 것: 받은 인자를 적고, 시험이 시킨 대로 실패하거나 멈춰 있는다.

환경 변수 (시험이 준다)
  FAKE_CALLS       불린 기록을 한 줄에 JSON 하나로 쌓는 파일
  FAKE_FAIL        이 번호의 스크립트는 3 으로 끝난다 (예: 32)
  FAKE_SLEEP       이 번호의 스크립트는 pid 를 FAKE_PIDS 에 적고 멈춰 있는다 (취소 시험)
  FAKE_GRANDCHILD  멈춰 있기 전에 자식 프로세스를 하나 띄우고 그 pid 도 적는다 (32번이 GPU 파이썬을 띄우는 것처럼)
  FAKE_BLOCK       이 자리에 폴더를 만든다 (result.json 자리를 막아 결과를 못 쓰게 하는 시험)
  FAKE_STUBBORN    멈춰 있는 동안 SIGTERM 을 못 들은 척한다 (강제로 끝내야 끝난다)
"""
import json
import os
import signal
import subprocess
import sys
import time


def begin(number):
    calls = os.environ.get("FAKE_CALLS")
    if calls:
        with open(calls, "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(script=number, argv=sys.argv[1:], python=sys.executable, cwd=os.getcwd(),
                                    gpu_env=os.environ.get("PC2MESH_GPU_PYTHON"))) + "\n")
    if os.environ.get("FAKE_BLOCK"):
        os.makedirs(os.environ["FAKE_BLOCK"], exist_ok=True)
    if os.environ.get("FAKE_FAIL") == number:
        print(f"{number}번이 일부러 실패했다")
        sys.exit(3)
    if os.environ.get("FAKE_SLEEP") == number:
        pids = [os.getpid()]
        if os.environ.get("FAKE_GRANDCHILD"):
            pids.append(subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"]).pid)
        with open(os.environ["FAKE_PIDS"], "w") as f:
            json.dump(pids, f)
        if os.environ.get("FAKE_STUBBORN"):
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
        print(f"{number}번이 멈춰 있다", flush=True)
        time.sleep(120)
