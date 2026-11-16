"""Command-line entry point for artifact generation."""

import argparse

from config import ARTIFACTS_DIR, DATASET_PATH, SPECTER2_MAX_LENGTH
from .embeddings import make_embeddings
from .projections import make_projections


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute ArXiv retrieval and projection artifacts")
    parser.add_argument("command", nargs="?", choices=["build", "projections"], default="build")
    parser.add_argument("--dataset", type=str, default=str(DATASET_PATH))
    parser.add_argument("--artifacts", type=str, default=str(ARTIFACTS_DIR))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=SPECTER2_MAX_LENGTH)
    parser.add_argument("--device", type=str, default=None, help="torch device, e.g. cuda or cpu")
    parser.add_argument("--projection-batch-size", type=int, default=4096)
    parser.add_argument("--umap-fit-sample-size", type=int, default=100_000)
    parser.add_argument("--umap-n-neighbors", type=int, default=15)
    parser.add_argument("--umap-min-dist", type=float, default=0.1)
    parser.add_argument("--random-state", type=int, default=42)
    arguments = parser.parse_args()
    if arguments.command == "projections":
        directory = make_projections(
            artifacts_dir=arguments.artifacts,
            projection_batch_size=arguments.projection_batch_size,
            umap_fit_sample_size=arguments.umap_fit_sample_size,
            umap_n_neighbors=arguments.umap_n_neighbors,
            umap_min_dist=arguments.umap_min_dist,
            random_state=arguments.random_state,
        )
        print(f"Saved 64D vectors and category-colored UMAP artifacts to {directory}")
        return

    result = make_embeddings(
        dataset_path=arguments.dataset,
        artifacts_dir=arguments.artifacts,
        batch_size=arguments.batch_size,
        max_length=arguments.max_length,
        device=arguments.device,
    )
    print(
        f"Saved {result.document_count:,} documents with {result.embedding_dimension}-D "
        f"SPECTER2 vectors to {result.directory}"
    )


if __name__ == "__main__":
    main()