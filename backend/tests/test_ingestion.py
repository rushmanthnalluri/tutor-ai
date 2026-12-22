"""Run from backend with python -m unittest discover -s tests."""

import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import chromadb
import numpy as np
import torch
from bson import ObjectId
from fastapi import FastAPI
from fastapi.testclient import TestClient

from controller.embeddingController import router as embedding_router
from controller.ingestionController import router
from service.jwtService import generateToken


class IngestionTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(router)
        app.include_router(embedding_router)
        self.book_id = ObjectId()
        self.books = [
            {"_id": self.book_id, "title": "Planets", "description": "Earth  orbits\nthe sun"},
            {"_id": ObjectId(), "description": " "},
            {"_id": ObjectId(), "description": None},
            {"_id": ObjectId()},
        ]
        books = Mock()
        books.find.return_value.to_list = AsyncMock(return_value=self.books)
        app.state.db = {"books": books}

        chroma = chromadb.EphemeralClient()
        name = f"test-{uuid4()}"
        self.collection = chroma.create_collection(name, metadata={"hnsw:space": "cosine"})
        self.addCleanup(chroma.delete_collection, name)
        app.state.chromaBookCollection = self.collection
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.headers = {"Authorization": f"Bearer {generateToken('test', 'student')}"}

    def post(self, path, body):
        return self.client.post("/ingestion/" + path, json=body, headers=self.headers)

    def test_load_books(self):
        for path in ("loadbooks", "loadBooks"):
            result = self.post(path, {"chunkSize": 3, "chunkOverlap": 2}).json()
            self.assertEqual(result["totalBooks"], 4)
            self.assertEqual(result["validBooks"], 1)
            self.assertEqual(result["totalChunks"], 2)
            self.assertEqual(result["chunks"][0]["_id"], str(self.book_id))
            self.assertEqual([c["text"] for c in result["chunks"]],
                             ["Earth orbits the", "orbits the sun"])

    def test_store_and_search(self):
        # Keep the regression test independent of remote model downloads.
        with patch("service.ingestionService.loadEmbeddingModel") as load:
            load.return_value.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
            self.assertEqual(self.post("search", {"query": "Earth"}).json()["results"], [])
            for _ in range(2):
                result = self.post("storechunks", {}).json()
                self.assertTrue(result["status"], result)
            self.assertEqual(self.collection.count(), 1)
            search = self.post("search", {"query": "Earth", "topK": 1}).json()
            self.assertEqual(search["results"], [{
                "chunkId": f"{self.book_id}_0", "title": "Planets",
                "text": "Earth orbits the sun", "distance": 0.0,
            }])

    def test_empty_books(self):
        self.books.clear()
        self.assertFalse(self.post("storechunks", {}).json()["status"])
        self.assertEqual(self.collection.count(), 0)

    def test_invalid_requests(self):
        for path in ("loadbooks", "storechunks"):
            self.assertEqual(self.post(path, {"chunkSize": 2, "chunkOverlap": 2}).status_code, 422)
        for body in ({"query": "   "}, {"query": "test", "topK": 0}):
            self.assertEqual(self.post("search", body).status_code, 422)

    def test_sparse_search_skips_unusable_descriptions(self):
        for expected in (1, 0):
            for route in ("bm25search", "tfidfsearch"):
                response = self.client.post(
                    f"/embedding/{route}", json={"query": "Earth"}, headers=self.headers
                ).json()
                self.assertTrue(response["status"], response)
                self.assertEqual(response["documentsCompared"], expected)
                self.assertEqual(len(response["result"]), expected)
            self.books.clear()

    def test_vector_search_skips_missing_or_incompatible_vectors(self):
        self.books[0]["vector"] = [1.0, 0.0]
        self.books[1]["vector"] = [0.0]
        with patch("service.embeddingService.loadEmbeddingModel") as load:
            load.return_value.encode.return_value = torch.tensor([1.0, 0.0])
            result = self.client.post(
                "/embedding/searchvector", json={"query": "Earth"}, headers=self.headers
            ).json()
        self.assertEqual(result["documentsCompared"], 1)
        self.assertEqual(result["results"][0]["similarityScore"], 1.0)

    def test_requires_authentication(self):
        for path in ("loadbooks", "storechunks", "search"):
            for headers in ({}, {"Authorization": "Bearer invalid"}):
                response = self.client.post("/ingestion/" + path, json={}, headers=headers)
                self.assertEqual(response.status_code, 401)
