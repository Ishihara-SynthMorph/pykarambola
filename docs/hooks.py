"""MkDocs hooks to include root-level assets, notebooks, and docs without duplicating files."""

from pathlib import Path
from mkdocs.plugins import event_priority
from mkdocs.structure.files import File


REPO_ROOT = Path(__file__).resolve().parent.parent

INCLUDED_ASSETS = [
    "assets/logo.svg",
    "assets/banner.png",
    "assets/demo_raw.png",
    "assets/demo_segmented.png",
    "assets/demo_pca_full.png",
    "assets/demo_mesh_full.png",
]

INCLUDED_NOTEBOOKS = [
    "examples/demo.ipynb",
    "examples/segmentation_workflow.ipynb",
    "examples/multilabel_image_workflow.ipynb",
    "examples/minkowski_additivity.ipynb",
    "examples/parallel_processing.ipynb",
]

INCLUDED_ROOT_DOCS = {
    "CHANGELOG.md": "changelog.md",
    "CONTRIBUTING.md": "contributing.md",
}


@event_priority(100)
def on_files(files, config):
    dest_dir = config["site_dir"]
    use_dir_urls = config["use_directory_urls"]

    for rel_path in INCLUDED_ASSETS + INCLUDED_NOTEBOOKS:
        if (REPO_ROOT / rel_path).is_file():
            files.append(
                File(
                    path=rel_path,
                    src_dir=str(REPO_ROOT),
                    dest_dir=dest_dir,
                    use_directory_urls=use_dir_urls,
                )
            )

    for src_name, dest_name in INCLUDED_ROOT_DOCS.items():
        src_file = REPO_ROOT / src_name
        if src_file.is_file():
            content = src_file.read_text(encoding="utf-8")
            content = content.replace("(CHANGELOG.md)", "(changelog.md)")
            files.append(
                File.generated(
                    config=config,
                    src_uri=dest_name,
                    content=content,
                )
            )

    return files
