"""
노트북에서 스크립트를 다시 돌리되 저장소 폴더는 건드리지 않게 하는 도우미 (B 담당)

스크립트는 결과를 ROOT/outputs · ROOT/logs 에 쓴다 (ROOT = 스크립트 파일 위치 기준).
그래서 임시 폴더에 작은 저장소 사본을 만들고 거기 있는 스크립트를 돌리면 결과가 모두 임시 폴더에 쓰인다.

  임시 폴더/
    src/      복사 (작다)
    outputs/  복사 (38MB 안팎. 앞 단계 결과를 읽는 스크립트가 있어서 필요)
    logs/     복사 (Test 잠금 파일 · 발동 규칙 json 을 읽는다)
    data/     연결만 (Windows 정션 · 그 밖은 심볼릭 링크). 읽기만 한다
    config/   연결만

  data 는 크기가 커서 복사하지 않고 연결한다. 여기서 부르는 스크립트는 data 에 쓰지 않는다.
  run() 이 끝날 때 data 안 파일 수 · 크기 · 수정 시각이 그대로인지 확인하고, 바뀌었으면 멈춘다.

쓰는 법 (노트북)
    import sys; sys.dont_write_bytecode = True      # 저장소 src 에 __pycache__ 를 만들지 않게
    from src.sandbox_run import Sandbox
    box = Sandbox(ROOT)                               # 임시 폴더 만들기
    box.run('src/analysis/combined_eval.py', '--test')
    OUT = box.root                                    # 이 아래 outputs/ 에서 결과를 읽는다
    box.cleanup()                                     # 다 보고 나서 지우기 (연결을 먼저 끊고 지운다)
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

COPY = ["src", "outputs", "logs"]
LINK = ["data", "config"]


def _link(target: Path, link: Path) -> None:
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))   # 관리자 권한 없이 만들 수 있는 폴더 연결
    else:
        os.symlink(target, link, target_is_directory=True)


def _unlink(link: Path) -> None:
    """연결만 끊는다. 원래 폴더 안은 건드리지 않는다."""
    if os.name == "nt":
        os.rmdir(link)        # 정션은 rmdir 로 연결만 지워진다 (내용이 있는 진짜 폴더면 실패)
    else:
        os.unlink(link)


def _snapshot(folder: Path) -> dict:
    out = {}
    for dirpath, _, files in os.walk(folder):
        for f in files:
            p = Path(dirpath) / f
            st = p.stat()
            out[str(p.relative_to(folder))] = (st.st_size, st.st_mtime_ns)
    return out


class Sandbox:
    def __init__(self, repo_root: Path, prefix: str = "b_notebook_"):
        self.repo = Path(repo_root).resolve()
        self.root = Path(tempfile.mkdtemp(prefix=prefix))
        ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
        for name in COPY:
            shutil.copytree(self.repo / name, self.root / name, ignore=ignore)
        for name in LINK:
            _link(self.repo / name, self.root / name)
        print(f"임시 폴더: {self.root}  (outputs · logs 는 여기 사본에만 쓴다)")

    def run(self, script: str, *args: str) -> None:
        """임시 폴더 안의 스크립트를 돌린다. 저장소 data 가 바뀌면 멈춘다."""
        before = _snapshot(self.repo / "data")
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
        cmd = [sys.executable, str(self.root / script), *args]
        print("실행:", script, *args, flush=True)
        r = subprocess.run(cmd, cwd=self.root, env=env, capture_output=True, text=True, encoding="utf-8",
                           errors="replace")
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise RuntimeError(f"{script} 실패 (코드 {r.returncode})")
        if _snapshot(self.repo / "data") != before:
            raise RuntimeError(f"{script} 가 저장소 data/ 를 바꿨습니다. 이 스크립트는 샌드박스로 돌리면 안 됩니다.")

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def cleanup(self) -> None:
        for name in LINK:
            link = self.root / name
            if link.exists() or link.is_symlink():
                _unlink(link)
        shutil.rmtree(self.root)
        print("임시 폴더를 지웠습니다:", self.root)
