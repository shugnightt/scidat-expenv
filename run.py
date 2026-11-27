"""Command-line interface for a detached server worker and verified local import."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from pipeline.io import identifier, lock, read, save
from pipeline.status import utc

ROOT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description="SciDat — управление итерацией")
    commands = p.add_subparsers(dest="command", required=True)
    launch = commands.add_parser("start", help="Начать или продолжить итерацию в фоне")
    launch.add_argument("--dataset", type=Path, required=True, help="Каталог с manifest.json")
    launch.add_argument("--run", required=True, metavar="ID")
    launch.add_argument("--config", type=Path, help="JSON с переопределениями параметров")
    launch.add_argument("--foreground", action="store_true", help="Выполнить в текущем терминале")
    launch.add_argument("--synthetic", action="store_true", help="Технический тест без сети и моделей")
    launch.add_argument("--ticket", help=argparse.SUPPRESS)
    inspect = commands.add_parser("status", help="Показать состояние и проверить блокировку процесса")
    inspect.add_argument("--run", required=True, metavar="ID")
    bring = commands.add_parser("import", help="Проверить и импортировать ZIP из exports")
    bring.add_argument("archive", type=Path)
    for cmd in (launch, inspect, bring):
        cmd.add_argument("--workspace", type=Path, default=ROOT, help="Корень runs/ и exports/")
    return p


def state(args):
    directory = args.workspace / "runs" / identifier(args.run)
    if (directory / "archive-manifest.json").is_file():
        return {"run_id": args.run, "status": "imported"}
    path = directory / "status.json"
    if not path.is_file():
        raise ValueError("Состояние запуска пока отсутствует")
    data = read(path)
    if (directory / "receipt.json").is_file():
        data.update(status="complete", reason=None)
        return data
    if data["status"] == "running":
        try:
            with lock(args.workspace / ".runtime" / (args.run + ".lock")):
                data.update(status="interrupted", reason="Блокировка процесса освобождена до завершения")
        except RuntimeError:
            pass
    return data


def launch(args):
    args.workspace = args.workspace.resolve()
    run_id = identifier(args.run)
    root = args.workspace / ".runtime"
    directory = args.workspace / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    if args.foreground:
        from pipeline.iteration import execute
        return execute(args)
    token = uuid.uuid4().hex
    ticket = root / "launch" / (token + ".json")
    command = [sys.executable, str(ROOT / "run.py"), "start", "--foreground", "--ticket", token,
               "--dataset", str(args.dataset.resolve()), "--workspace", str(args.workspace), "--run", run_id]
    if args.config:
        command.extend(["--config", str(args.config.resolve())])
    if args.synthetic:
        command.append("--synthetic")
    kwargs = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    with (directory / "worker.log").open("ab") as out:
        proc = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=out, **kwargs)
    import time
    for _ in range(150):
        if ticket.exists():
            notice = read(ticket)
            if notice["status"] == "failed":
                raise RuntimeError(notice["reason"])
            return notice
        if proc.poll() is not None:
            raise RuntimeError(f"Процесс завершился с кодом {proc.returncode}. Подробности в {directory / 'worker.log'}")
        time.sleep(0.1)
    return {"status": "starting", "pid": proc.pid, "run_id": run_id, "log": str(directory / "worker.log")}


def main():
    args = parser().parse_args()
    try:
        if args.command == "import":
            from pipeline.archive import import_run
            output = import_run(args.archive, args.workspace.resolve() / "runs")
        elif args.command == "status":
            output = state(args)
        else:
            output = launch(args)
        print(json.dumps(output, ensure_ascii=False, indent=2, default=str))
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        msg = str(exc) or type(exc).__name__
        key = os.environ.get("LLM_API_KEY")
        if key:
            msg = msg.replace(key, "[redacted]")
        if getattr(args, "ticket", None):
            save(args.workspace / ".runtime/launch" / (identifier(args.ticket) + ".json"),
                 dict(status="failed", reason=msg, updated_at=utc()))
        print(msg, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
