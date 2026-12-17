"""GitLab'ın herkese açık şirket el kitabından (handbook) bir bölümü indirir.

GitLab, şirket içi wiki'sini herkese açık tutuyor: izinler, yan haklar, işe alım,
mühendislik süreçleri... Gerçek bir şirket wiki'si olduğu için bu projeyi
denemek için ideal. Kaynak: https://gitlab.com/gitlab-com/content-sites/handbook

Depo çok büyük olduğu için tamamını değil, yalnızca seçilen klasörleri indirir
(git sparse checkout). Git yüklü olmalıdır.

Kullanım:
    python scripts/prepare_gitlab.py
    python scripts/prepare_gitlab.py --dirs people-group total-rewards finance
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://gitlab.com/gitlab-com/content-sites/handbook.git"
DEFAULT_DIRS = ["people-group", "total-rewards"]


def git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", default=DEFAULT_DIRS, help="content/handbook altındaki klasörler")
    p.add_argument("--out", type=Path, default=Path("data/gitlab"))
    p.add_argument("--repo", default=REPO, help=argparse.SUPPRESS)  # testler için
    p.add_argument("--max-files", type=int, default=400, help="API kotasını korumak için dosya sınırı")
    args = p.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        repo = Path(tmp) / "handbook"
        print("GitLab handbook deposu indiriliyor (yalnızca seçilen klasörler)...")
        git("clone", "--depth", "1", "--filter=blob:none", "--sparse", args.repo, str(repo))
        git("sparse-checkout", "set", *[f"content/handbook/{d}" for d in args.dirs], cwd=repo)
        commit = git("rev-parse", "--short", "HEAD", cwd=repo)

        base = repo / "content" / "handbook"
        files: list[Path] = []
        for d in args.dirs:
            if not (base / d).exists():
                print(f"  UYARI: '{d}' klasörü bulunamadı, atlanıyor.")
                continue
            files += sorted((base / d).rglob("*.md"))
        if not files:
            available = sorted(x.name for x in base.iterdir() if x.is_dir()) if base.exists() else []
            raise SystemExit("Hiç dosya bulunamadı. Mevcut klasörlerden bazıları: " + ", ".join(available[:30]))
        if len(files) > args.max_files:
            print(f"  {len(files)} dosya bulundu, ilk {args.max_files} tanesi alınıyor (--max-files ile değiştir).")
            files = files[: args.max_files]

        if args.out.exists():
            shutil.rmtree(args.out)
        for f in files:
            target = args.out / f.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)

    (args.out / "KAYNAK.txt").write_text(
        f"GitLab Handbook, commit {commit}\n{args.repo}\nKlasörler: {', '.join(args.dirs)}\n", encoding="utf-8"
    )
    print(f"{len(files)} Markdown dosyası -> {args.out}/ (commit {commit})")
    print("Sıradaki adım: python scripts/generate_questions.py")


if __name__ == "__main__":
    main()
