"""python -m pc2mesh run | validate | check."""
import argparse
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pc2mesh", description="점군 → 시뮬레이터용 월드 묶음 (번호 스크립트를 차례로 부른다)")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="점군 하나를 월드 묶음으로 만든다. 결과 폴더에 result.json 과 world/ 가 생긴다")
    p.add_argument("--input", required=True, help="점군 파일 (.e57 .ply .pcd .las .xyz .txt). 읽기만 한다")
    p.add_argument("--work", required=True, help="작업 폴더. 없거나 비어 있거나 앞선 run 이 쓰던 폴더. 중간 결과를 두고, 부르는 쪽이 통째로 지운다")
    p.add_argument("--out", required=True, help="결과 폴더. 없거나 비어 있어야 한다")
    p.add_argument("--config", required=True, help="설정 파일 (pc2mesh_config/v1)")
    p.add_argument("--world-name", help="월드 이름 (world.sdf 의 <world name>). 영문으로 시작하고 영문·숫자·밑줄만 쓴다. 기본: <입력 파일 이름>_world")
    p = sub.add_parser("validate", help="월드 묶음 폴더가 계약에 맞는지 검사한다")
    p.add_argument("world", help="월드 묶음 폴더 (world.sdf 가 있는 곳)")
    p.add_argument("--budget", choices=["warn", "error"], default="warn", help="예산을 넘은 것을 경고로 둘지 실패로 할지 (기본: warn)")
    p = sub.add_parser("check", help="시작할 때 검사만 한다 (설정, 스크립트, 라이브러리, GPU 파이썬)")
    p.add_argument("--config", required=True, help="설정 파일 (pc2mesh_config/v1)")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):   # 계약: 표준 출력과 표준 오류는 UTF-8 이다 (부르는 쪽의 로캘과 상관없이)
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    if args.command == "validate":
        from .validate import main as validate   # numpy 를 쓴다

        return validate(args.world, args.budget)
    from . import run

    if args.command == "check":
        return run.check_command(args.config)
    return run.run(args.input, args.work, args.out, args.config, args.world_name)


if __name__ == "__main__":
    sys.exit(main())
