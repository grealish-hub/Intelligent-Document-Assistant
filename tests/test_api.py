"""本机接口的基础契约测试。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import app


class HealthEndpointTests(unittest.TestCase):
    def test_preview_rejects_invalid_dates_without_modifying_records(self) -> None:
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from app.application import LearningAppConfig, create_learning_service

        with TemporaryDirectory() as directory:
            service = create_learning_service(LearningAppConfig(Path(directory) / 'test.db'))
            service.record_note('测试笔记')
            with patch('app.api.learning.create_learning_service', return_value=service), TestClient(app) as client:
                self.assertEqual(client.post('/api/learning/memories/preview', json={'cutoff': 'bad', 'record_types': ['note']}).status_code, 400)
                response = client.post('/api/learning/memories/preview', json={'cutoff': '2099-01-01', 'record_types': ['note']})
                self.assertEqual(len(response.json()['records']), 1)
                self.assertEqual(service.get_progress().note_count, 1)

    def test_archive_clears_only_selected_session(self) -> None:
        from datetime import datetime, timezone
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from app.memory import MemoryStore, QuestionAnswerEpisode
        from app.learning import LearningService
        from app.qa.service import QuestionAnswerResult

        class FakeQA:
            def __init__(self): self.turns = []
            def ask(self, question):
                self.turns.append(question)
                return QuestionAnswerResult(question, str(len(self.turns)), (), None)
            def clear_session(self): self.turns.clear()

        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / 'test.db')
            service = LearningService(store)
            service.initialize()
            now = datetime.now(timezone.utc)
            episode_id = store.save_episode(QuestionAnswerEpisode('原问题', '原回答', (), now))
            summary_id = service.save_memory_consolidation('摘要', (episode_id,), now)
            with patch('app.api.questions.create_question_answer_service', side_effect=lambda _: FakeQA()), patch('app.api.learning.create_learning_service', return_value=service), TestClient(app) as client:
                first, second = [client.post('/api/questions/sessions').json()['session_id'] for _ in range(2)]
                def ask(token):
                    return client.post('/api/questions/ask', json={'session_id': token, 'question': '问题', 'collection': 'test'}).json()['answer']
                self.assertEqual(ask(first), '1')
                self.assertEqual(ask(second), '1')
                response = client.post('/api/learning/memories/archive', json={'session_id': first, 'consolidation_id': summary_id, 'episode_ids': [episode_id], 'confirmed': True})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(ask(first), '1')
                self.assertEqual(ask(second), '2')
                self.assertEqual(client.post(f'/api/learning/memories/archived/{episode_id}/restore').status_code, 200)
                self.assertEqual(store.list_recent_episodes()[0].question, '原问题')

    def test_empty_collection_reports_actionable_error(self) -> None:
        from app.application import EmptyDocumentCollectionError, create_question_answer_retriever, QuestionAnswerAppConfig

        with patch('app.application.ChromaVectorRetriever') as vector, patch('app.application.get_embeddings'):
            vector.return_value.load_indexed_chunks.return_value = []
            for mode in ('bm25', 'hybrid'):
                with self.assertRaises(EmptyDocumentCollectionError):
                    create_question_answer_retriever(QuestionAnswerAppConfig(retriever_mode=mode))

        with TestClient(app) as client, patch('app.api.questions.create_question_answer_service', side_effect=EmptyDocumentCollectionError('所选集合没有文档，请先在文档库完成索引。')):
            token = client.post('/api/questions/sessions').json()['session_id']
            response = client.post('/api/questions/ask', json={'session_id': token, 'question': 'java', 'collection': 'empty'})
            self.assertEqual(response.status_code, 400)
            self.assertIn('没有文档', response.json()['detail'])

    def test_health_returns_api_process_status(self) -> None:
        with TestClient(app) as client:
            response = client.get("/api/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_upload_analysis_and_index_use_server_staged_file(self) -> None:
        class FakeService:
            def index_uploaded_markdown(self, path, *, split_mode):
                self.content = path.read_text(encoding='utf-8')
                self.mode = split_mode
                return SimpleNamespace(document_id='doc_1', source_file=path.name,
                    structure_mode=split_mode, chunk_count=2, indexed_count=2,
                    memory_warning='internal detail')

        service = FakeService()
        with TestClient(app) as client, patch('app.api.documents.create_document_indexing_service', return_value=service):
            upload = client.post('/api/documents/uploads', files={'file': ('test.md', '# 一\n内容\n# 二\n内容'.encode('utf-8'), 'text/markdown')})
            self.assertEqual(upload.status_code, 200)
            self.assertEqual(upload.json()['analysis']['heading_count'], 2)
            token = upload.json()['upload_id']
            result = client.post('/api/documents/index', json={'upload_id': token, 'collection': 'test_collection', 'split_mode': 'plain_text'})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(service.mode, 'plain_text')
            self.assertIn('内容', service.content)
            self.assertNotIn('internal detail', result.text)
            self.assertEqual(client.post('/api/documents/index', json={'upload_id': token, 'collection': 'test_collection', 'split_mode': 'plain_text'}).status_code, 404)

    def test_reject_invalid_upload_and_arbitrary_path(self) -> None:
        with TestClient(app) as client:
            self.assertEqual(client.post('/api/documents/uploads', files={'file': ('bad.pdf', b'data')}).status_code, 400)
            self.assertEqual(client.post('/api/documents/uploads', files={'file': ('bad.md', b'\xff')}).status_code, 400)
            self.assertEqual(client.post('/api/documents/index', json={'upload_id': 'C:/private.md', 'collection': 'test', 'split_mode': 'plain_text'}).status_code, 404)

    def test_catalog_and_delete_delegate_selected_document(self) -> None:
        from app.retrieval.retrievers import IndexedDocument

        class FakeService:
            def list_indexed_documents(self):
                return [IndexedDocument('doc_1', 'test.md', 2)]

            def delete_document(self, document_id):
                self.deleted = document_id
                return SimpleNamespace(document_id=document_id, chunk_count=2, cleanup_warning=None)

        service = FakeService()
        with TestClient(app) as client, patch('app.api.documents.create_document_indexing_service', return_value=service):
            response = client.get('/api/documents/catalog', params={'collection': 'test_collection'})
            self.assertEqual(response.json()['documents'][0]['document_id'], 'doc_1')
            response = client.delete('/api/documents/doc_1', params={'collection': 'test_collection'})
            self.assertEqual(response.json()['chunk_count'], 2)
            self.assertEqual(service.deleted, 'doc_1')

    def test_expired_upload_is_removed_and_cannot_be_indexed(self) -> None:
        from app.api import documents

        with TestClient(app) as client:
            response = client.post('/api/documents/uploads', files={'file': ('test.md', b'# Title\nContent')})
            token = response.json()['upload_id']
            directory, path, _ = documents._uploads[token]
            documents._uploads[token] = (directory, path, documents.monotonic() - documents.UPLOAD_TTL - 1)
            documents.cleanup_uploads()
            self.assertFalse(path.exists())
            self.assertEqual(client.post('/api/documents/index', json={'upload_id': token, 'collection': 'test', 'split_mode': 'plain_text'}).status_code, 404)

    def test_perception_missing_is_explicit(self) -> None:
        fake = SimpleNamespace(get_document_perception=lambda _id: None)
        with TestClient(app) as client, patch('app.api.documents.create_learning_service', return_value=fake):
            self.assertEqual(client.get('/api/documents/perception/doc_1').json(), {'perception': None})

    def test_question_sessions_are_isolated_and_config_change_resets(self) -> None:
        from app.qa.service import QuestionAnswerResult, AnswerCitation

        class FakeQA:
            def __init__(self): self.questions = []
            def ask(self, question):
                self.questions.append(question)
                return QuestionAnswerResult(question, f'轮次 {len(self.questions)}', (AnswerCitation('a.md', '章节', 1),), 1)
            def clear_session(self): self.questions.clear()

        with TestClient(app) as client, patch('app.api.questions.create_question_answer_service', side_effect=lambda _config: FakeQA()):
            first = client.post('/api/questions/sessions').json()['session_id']
            second = client.post('/api/questions/sessions').json()['session_id']
            payload = {'session_id': first, 'question': '问题', 'collection': 'sample'}
            self.assertEqual(client.post('/api/questions/ask', json=payload).json()['answer'], '轮次 1')
            self.assertEqual(client.post('/api/questions/ask', json=payload).json()['answer'], '轮次 2')
            self.assertEqual(client.post('/api/questions/ask', json={**payload, 'session_id': second}).json()['answer'], '轮次 1')
            response = client.post('/api/questions/ask', json={**payload, 'retriever_mode': 'bm25'})
            self.assertEqual(response.json()['answer'], '轮次 1')
            self.assertEqual(response.json()['citations'][0]['source_file'], 'a.md')
            client.post(f'/api/questions/sessions/{first}/clear')
            self.assertEqual(client.post('/api/questions/ask', json={**payload, 'retriever_mode': 'bm25'}).json()['answer'], '轮次 1')
            self.assertEqual(client.post('/api/questions/ask', json={**payload, 'question': ' '}).status_code, 400)

    def test_expired_session_is_removed_but_active_session_is_preserved(self) -> None:
        from app.api import questions

        with TestClient(app) as client:
            token = client.post('/api/questions/sessions').json()['session_id']
            session = questions.acquire_session(token)
            session.touched = questions.monotonic() - questions.SESSION_TTL - 1
            questions.cleanup_sessions()
            self.assertIn(token, questions._sessions)
            questions.release_session(session)
            session.touched = questions.monotonic() - questions.SESSION_TTL - 1
            questions.cleanup_sessions()
            self.assertEqual(client.post(f'/api/questions/sessions/{token}/clear').status_code, 404)

    def test_same_session_operations_are_serialized(self) -> None:
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from app.api import questions

        token = questions.create_session()['session_id']
        first = questions.acquire_session(token)
        entered = Event()

        def second_operation():
            second = questions.acquire_session(token)
            entered.set()
            questions.release_session(second)

        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(second_operation)
            try:
                self.assertFalse(entered.wait(0.1))
            finally:
                questions.release_session(first)
            future.result(timeout=3)
        self.assertTrue(entered.is_set())
        questions.cleanup_sessions(all_sessions=True)

    def test_learning_center_uses_isolated_database_and_exports_report(self) -> None:
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from app.application import LearningAppConfig, create_learning_service

        with TemporaryDirectory() as directory:
            config = LearningAppConfig(memory_database_path=Path(directory) / 'learning.db')
            with patch('app.api.learning.create_learning_service', side_effect=lambda: create_learning_service(config)), TestClient(app) as client:
                self.assertEqual(client.post('/api/learning/notes', json={'content': '  '}).status_code, 400)
                self.assertEqual(client.post('/api/learning/notes', json={'content': '测试笔记'}).status_code, 200)
                self.assertEqual(client.post('/api/learning/concepts', json={'name': '测试概念', 'summary': '总结', 'user_understanding': '理解'}).status_code, 200)
                overview = client.get('/api/learning/overview').json()
                self.assertEqual(overview['progress']['note_count'], 1)
                self.assertEqual(overview['progress']['concept_count'], 1)
                self.assertEqual(client.get('/api/learning/review').json()['items'][0]['name'], '测试概念')
                report = client.get('/api/learning/report')
                self.assertEqual(report.status_code, 200)
                self.assertIsInstance(json.loads(report.content), dict)

    def test_memory_consolidation_archive_and_restore(self) -> None:
        from datetime import datetime, timezone
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from app.memory import MemoryStore, QuestionAnswerEpisode
        from app.learning import LearningService
        from langchain_core.language_models.fake_chat_models import FakeListChatModel

        with TemporaryDirectory() as directory:
            store = MemoryStore(Path(directory) / 'test.db')
            store.initialize()
            episode_id = store.save_episode(QuestionAnswerEpisode('测试问题', '测试回答', (), datetime(2020, 1, 1, tzinfo=timezone.utc)))
            def service():
                result = LearningService(store, consolidation_model=FakeListChatModel(responses=['测试摘要']))
                result.initialize()
                return result
            with patch('app.api.learning.create_learning_service', side_effect=service), patch('app.api.learning.create_learning_consolidation_service', side_effect=service), TestClient(app) as client:
                session = client.post('/api/questions/sessions').json()['session_id']
                cutoff = {'cutoff': '2021-01-01', 'record_types': ['episode']}
                self.assertEqual(len(client.post('/api/learning/memories/preview', json=cutoff).json()['records']), 1)
                draft = client.post('/api/learning/memories/draft', json=cutoff).json()
                self.assertEqual(draft['source_episode_ids'], [episode_id])
                saved = client.post('/api/learning/memories/consolidations', json={'summary': draft['summary'], 'source_episode_ids': draft['source_episode_ids']}).json()['id']
                payload = {'session_id': session, 'consolidation_id': saved, 'episode_ids': [episode_id], 'confirmed': False}
                self.assertEqual(client.post('/api/learning/memories/archive', json=payload).status_code, 400)
                self.assertEqual(client.post('/api/learning/memories/archive', json={**payload, 'confirmed': True}).status_code, 200)
                self.assertEqual(client.get('/api/learning/memories/archived').json()['items'][0]['episode_id'], episode_id)
                self.assertEqual(client.post(f'/api/learning/memories/archived/{episode_id}/restore').status_code, 200)
                self.assertEqual(client.get('/api/learning/memories/archived').json()['items'], [])


if __name__ == "__main__":
    unittest.main()
