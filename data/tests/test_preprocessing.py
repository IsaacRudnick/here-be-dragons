import json
import sqlite3
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.embeddings import make_embeddings
from src.projections import make_projections
from src.preprocessing import (
    canonicalize_arxiv_id,
    get_category_family,
    get_category_rgb,
    iter_arxiv_papers,
)
from src.query import encode_query
from src.storage import load_embeddings
from src.tfidf import make_tf_idf


class PreprocessingTests(unittest.TestCase):
    def test_arxiv_id_is_canonical_and_versionless(self):
        self.assertEqual(canonicalize_arxiv_id(" 0708.0094v2 "), "0708.0094")
        self.assertNotEqual(canonicalize_arxiv_id("0708.0094v1"), canonicalize_arxiv_id("0708.0098v1"))

    def test_category_family_and_rgb_are_stable(self):
        self.assertEqual(get_category_family("cs.AI math.OC"), "cs")
        self.assertEqual(get_category_family("hep-ph"), "physics")
        self.assertEqual(get_category_family("unknown.topic"), "other")
        self.assertEqual(get_category_rgb("cs.AI"), (0.0, 0.447, 0.698))

    def test_first_version_date_controls_inclusive_cutoff(self):
        records = [
            {
                "id": "before-cutoff",
                "title": "A paper",
                "abstract": "Its abstract",
                "versions": [{"created": "Wed, 31 Dec 2025 23:59:00 GMT"}],
                "update_date": "2026-01-01",
            },
            {
                "id": "after-cutoff",
                "title": "Another paper",
                "abstract": "Another abstract",
                "versions": [
                    {"created": "Thu, 1 Jan 2026 00:00:00 GMT"},
                    {"created": "Wed, 31 Dec 2025 00:00:00 GMT"},
                ],
            },
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            dataset = Path(temporary_dir) / "sample.jsonl"
            dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            papers = list(iter_arxiv_papers(dataset, date(2025, 12, 31)))

        self.assertEqual([paper.arxiv_id for paper in papers], ["before-cutoff"])

    def test_category_filter_uses_first_listed_category(self):
        records = [
            {
                "id": f"paper-{index}",
                "title": "A paper",
                "abstract": "Its abstract",
                "categories": categories,
                "versions": [{"created": "Wed, 1 Jan 2025 00:00:00 GMT"}],
            }
            for index, categories in enumerate(["cs.RO", "math.OC cs.RO", "cs.CV cs.RO"])
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            dataset = Path(temporary_dir) / "categories.jsonl"
            dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            papers = list(iter_arxiv_papers(dataset, chosen_categories=["cs.RO"]))

        self.assertEqual([paper.arxiv_id for paper in papers], ["paper-0"])

    def test_parser_ranks_latest_version_metadata(self):
        record = {
            "id": "0708.0094v2",
            "title": "Latest title",
            "abstract": "Latest abstract",
            "categories": "cs.AI",
            "versions": [
                {"version": "v1", "created": "Wed, 1 Jan 2025 00:00:00 GMT"},
                {"version": "v2", "created": "Thu, 2 Jan 2025 00:00:00 GMT"},
            ],
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            dataset = Path(temporary_dir) / "versions.jsonl"
            dataset.write_text(json.dumps(record) + "\n", encoding="utf-8")
            paper = next(iter_arxiv_papers(dataset))

        self.assertEqual(paper.arxiv_id, "0708.0094")
        self.assertEqual(paper.version_number, 2)
        self.assertEqual(paper.categories, "cs.AI")
        self.assertGreater(paper.latest_version_timestamp, 0)
        self.assertEqual(paper.source_line, 1)

    def test_tfidf_rows_follow_input_order_and_vocabulary(self):
        documents = ["graph retrieval methods", "neural retrieval models"]
        vectors, vocabulary, idf_weights = make_tf_idf(documents)
        self.assertEqual(vectors.shape, (2, len(vocabulary)))
        self.assertEqual(len(idf_weights), len(vocabulary))
        self.assertIn("graph", vocabulary)

    def test_artifacts_keep_both_representations_on_the_same_rows(self):
        records = [
            {
                "id": "0708.0094v1",
                "title": "Shared title",
                "abstract": "Shared abstract",
                "categories": "cs.IR",
                "versions": [{"created": "Wed, 1 Jan 2025 00:00:00 GMT"}],
            },
            {
                "id": "0708.0098v1",
                "title": "Shared title",
                "abstract": "Shared abstract",
                "categories": "hep-ph",
                "versions": [{"created": "Thu, 2 Jan 2025 00:00:00 GMT"}],
            },
        ]

        def fake_encoder(papers, count, output_path, **kwargs):
            rows = list(papers)
            matrix = np.lib.format.open_memmap(
                output_path, mode="w+", dtype=np.float32, shape=(count, 2)
            )
            for row, _paper in enumerate(rows):
                matrix[row] = (row + 1, row + 11)
            matrix.flush()
            del matrix
            return 2

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset = root / "sample.jsonl"
            dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            with patch("src.embeddings.encode_papers_to_npy", side_effect=fake_encoder):
                make_embeddings(dataset, root / "artifacts", batch_size=1, categories=None)

            artifacts_dir = root / "artifacts"
            store = load_embeddings(artifacts_dir)
            try:
                self.assertEqual(store.row_for_arxiv_id("0708.0098"), 1)
                np.testing.assert_array_equal(
                    store.get_paper_specter2("0708.0098v1"),
                    np.array([2, 12], dtype=np.float32),
                )
                self.assertEqual(store.get_paper_tf_idf("0708.0098").shape[0], 1)
                self.assertEqual(store.transform_new_document("new unseen", "words").shape[0], 1)
                with self.assertRaisesRegex(FileNotFoundError, "run `python -m src projections`"):
                    store.get_specter2_64("0708.0098")
                with self.assertRaisesRegex(FileNotFoundError, "Complete paper records"):
                    store.get_paper_record("0708.0098")
            finally:
                store.close()

            specter2_64 = np.arange(128, dtype=np.float32).reshape(2, 64)
            tfidf_64 = specter2_64 + 100
            colors = np.array([get_category_rgb("cs.IR"), get_category_rgb("hep-ph")], dtype=np.float32)
            np.save(artifacts_dir / "specter2_64.npy", specter2_64)
            np.save(artifacts_dir / "tfidf_64.npy", tfidf_64)
            np.save(artifacts_dir / "category_rgb.npy", colors)
            np.save(
                artifacts_dir / "specter2_umap.npy",
                np.column_stack((np.array([[1, 2], [3, 4]], dtype=np.float32), colors)),
            )
            np.save(
                artifacts_dir / "tfidf_umap.npy",
                np.column_stack((np.array([[5, 6], [7, 8]], dtype=np.float32), colors)),
            )
            manifest_path = artifacts_dir / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["projections"] = {"components": 64}
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            store = load_embeddings(artifacts_dir)
            try:
                np.testing.assert_array_equal(
                    store.get_specter2_64("0708.0098"), specter2_64[1]
                )
                np.testing.assert_array_equal(
                    store.get_tfidf_truncated("0708.0098"), tfidf_64[1]
                )
                np.testing.assert_array_equal(
                    store.get_specter2_umap("0708.0098"),
                    np.array([3, 4, *colors[1]], dtype=np.float32),
                )
                np.testing.assert_array_equal(
                    store.get_tfidf_umap("0708.0098"),
                    np.array([7, 8, *colors[1]], dtype=np.float32),
                )
                paper = store.get_paper_record("0708.0098v1")
                self.assertEqual(paper.arxiv_id, "0708.0098")
                self.assertEqual((paper.title, paper.abstract, paper.category),
                                 ("Shared title", "Shared abstract", "hep-ph"))
                self.assertEqual(paper.row_index, 1)
                self.assertEqual(paper.specter2_embedding.shape, (2,))
                self.assertEqual(paper.tfidf_vector.shape[0], 1)
                self.assertEqual(paper.specter2_incremental_pca.shape, (64,))
                self.assertEqual(paper.tfidf_truncated_svd.shape, (64,))
                self.assertEqual(paper.specter2_umap.shape, (5,))
                self.assertEqual(paper.tfidf_umap.shape, (5,))
            finally:
                store.close()

    def test_duplicate_canonical_arxiv_ids_keep_latest_version(self):
        records = [
            {
                "id": "0708.0094v1",
                "title": "Old title",
                "abstract": "Old abstract",
                "categories": "cs.AI",
                "versions": [{"version": "v1", "created": "Wed, 1 Jan 2025 00:00:00 GMT"}],
            },
            {
                "id": "0708.0094v2",
                "title": "Latest title",
                "abstract": "Latest abstract",
                "categories": "math-ph",
                "versions": [
                    {"version": "v1", "created": "Wed, 1 Jan 2025 00:00:00 GMT"},
                    {"version": "v2", "created": "Thu, 2 Jan 2025 00:00:00 GMT"},
                ],
            },
        ]

        encoded_papers = []

        def fake_encoder(papers, count, output_path, **kwargs):
            selected = list(papers)
            encoded_papers.extend((paper.arxiv_id, paper.title, paper.abstract) for paper in selected)
            matrix = np.lib.format.open_memmap(
                output_path, mode="w+", dtype=np.float32, shape=(count, 2)
            )
            matrix[:] = 1
            matrix.flush()
            del matrix
            return 2

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset = root / "versions.jsonl"
            dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            artifacts_dir = root / "artifacts"
            with patch("src.embeddings.encode_papers_to_npy", side_effect=fake_encoder):
                result = make_embeddings(dataset, artifacts_dir, categories=None)

            self.assertEqual(result.document_count, 1)
            self.assertEqual(encoded_papers, [
                ("0708.0094", "Latest title", "Latest abstract")
            ])
            connection = sqlite3.connect(artifacts_dir / "documents.sqlite3")
            try:
                rows = connection.execute(
                    "SELECT arxiv_id, title, abstract, categories FROM documents"
                ).fetchall()
            finally:
                connection.close()
            self.assertEqual(rows, [("0708.0094", "Latest title", "Latest abstract", "math-ph")])

    def test_projection_builder_writes_aligned_artifacts(self):
        records = [
            {
                "id": f"paper-{index}",
                "title": f"Research topic{index:03d}",
                "abstract": f"Study term{index:03d} shared vocabulary for retrieval",
                "categories": "cs.IR" if index % 2 == 0 else "hep-ph",
                "versions": [{"created": "Wed, 1 Jan 2025 00:00:00 GMT"}],
            }
            for index in range(72)
        ]

        def fake_encoder(papers, count, output_path, **kwargs):
            rows = list(papers)
            matrix = np.lib.format.open_memmap(
                output_path, mode="w+", dtype=np.float32, shape=(count, 768)
            )
            rng = np.random.default_rng(2025)
            matrix[:] = rng.normal(size=(len(rows), 768)).astype(np.float32)
            matrix.flush()
            del matrix
            return 768

        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            dataset = root / "sample.jsonl"
            artifacts_dir = root / "artifacts"
            dataset.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            with patch("src.embeddings.encode_papers_to_npy", side_effect=fake_encoder):
                make_embeddings(dataset, artifacts_dir, batch_size=8, categories=None)

            make_projections(
                artifacts_dir=artifacts_dir,
                projection_batch_size=64,
                umap_fit_sample_size=72,
                umap_n_neighbors=5,
                random_state=7,
            )
            store = load_embeddings(artifacts_dir)
            try:
                key = "paper-17"
                self.assertEqual(store.get_specter2_64(key).shape, (64,))
                self.assertEqual(store.get_tfidf_truncated(key).shape, (64,))
                plot_data = store.get_specter2_umap(key)
                self.assertEqual(plot_data.shape, (5,))
                np.testing.assert_allclose(plot_data[2:], get_category_rgb("hep-ph"), atol=1e-7)
                self.assertTrue(np.isfinite(plot_data[:2]).all())
                np.testing.assert_allclose(
                    store.get_tfidf_umap(key)[2:], get_category_rgb("hep-ph"), atol=1e-7
                )

                map_points = json.loads((artifacts_dir / "map_points.json").read_text(encoding="utf-8"))
                self.assertEqual(len(map_points["id"]), 72)
                self.assertEqual(map_points["id"][17], key)
                self.assertEqual(map_points["category"][17], "hep-ph")
                self.assertEqual(len(map_points["color"][17]), 3)

                # A query with a paper's text must get that paper's stored 64D vector.
                record = records[17]
                with patch("src.query.ARTIFACTS_DIR", artifacts_dir):
                    query_vector = encode_query(f"{record['title']} {record['abstract']}", "tfidf")
                np.testing.assert_allclose(query_vector, store.get_tfidf_truncated(key), atol=1e-5)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()