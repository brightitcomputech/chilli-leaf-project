from pathlib import Path


def resolve_checkpoint(
    project_root,
    model_directory,
    run_roots,
    fallback_files=(),
    configured_path=None,
):
    project_root = Path(project_root).resolve()

    def resolve(path):
        path = Path(path)
        return path.resolve() if path.is_absolute() else (project_root / path).resolve()

    if configured_path:
        configured = resolve(configured_path)
        if configured.is_file():
            return configured
        if configured.is_dir():
            for filename in ("best.pt", "last.pt"):
                checkpoint = configured / filename
                if checkpoint.is_file():
                    return checkpoint
        raise FileNotFoundError(
            f"Configured checkpoint does not exist: {configured}"
        )

    model_directory = resolve(model_directory)
    roots = [resolve(root) for root in run_roots]

    for filename in ("best.pt", "last.pt"):
        direct_candidates = [model_directory / filename]
        direct_candidates.extend(
            resolve(path)
            for path in fallback_files
            if Path(path).name == filename
        )
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate

        discovered = []
        for root in roots:
            if root.is_dir():
                discovered.extend(root.rglob(filename))
        discovered = sorted(
            (path for path in discovered if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if discovered:
            return discovered[0].resolve()

    return None
