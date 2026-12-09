"""
Unit tests for CheckBatchCost class.
Covers: stale-row cleanup (file_purpose scoping), paginated find_many,
the batch_processed-column fallback query, and routing of unmanaged
Vertex (raw gs:// input_file_id) and Bedrock (raw s3:// input_file_id,
ARN unified_object_id) batches with no managed unified id.
"""

import asyncio
import base64
import json
import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from copy import copy
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi import HTTPException

import litellm
from litellm.constants import MANAGED_OBJECT_STALENESS_CUTOFF_DAYS
from litellm.types.utils import LiteLLMBatch

if TYPE_CHECKING:
    from litellm.batches.batch_utils import BatchCostUsageResult

_IS_B64 = "litellm.proxy.openai_files_endpoints.common_utils._is_base64_encoded_unified_file_id"
_CLAIM_UNIFIED_BATCH_ID = (
    base64.urlsafe_b64encode(b"litellm_proxy;model_id:model-123;llm_batch_id:batch-456").decode().rstrip("=")
)
_CLAIM_OUTPUT_FILE_ID = "file-output-123"
_NOW: Final = datetime(2026, 1, 15, 12, tzinfo=timezone.utc)


def _fixed_clock() -> datetime:
    return _NOW


def _batch_cost_result(
    cost: float,
    usage: dict,
    models: list[str],
    successful_requests: int = 1,
    failed_requests: int = 0,
) -> "BatchCostUsageResult":
    """Build the BatchCostUsageResult calculate_batch_cost_and_usage now returns,
    for mocking it in tests that only care about cost/usage/models."""
    from litellm.batches.batch_utils import BatchCostUsageResult
    from litellm.types.utils import Usage

    return BatchCostUsageResult(
        cost=cost,
        usage=Usage(**usage),
        models=models,
        successful_requests=successful_requests,
        failed_requests=failed_requests,
    )


_UNMANAGED_VERTEX_INPUT_FILE_ID: Final = (
    "gs://bucket/litellm-vertex-files/publishers/google/models/gemini-2.5-flash/abc.jsonl"
)


def _unmanaged_vertex_file_object(
    input_file_id=_UNMANAGED_VERTEX_INPUT_FILE_ID,
    status="validating",
):
    """A LiteLLMBatch JSON blob shaped like what the managed-files hook stores for an
    unmanaged Vertex batch (raw gs:// input_file_id)."""
    from litellm.types.utils import LiteLLMBatch

    return LiteLLMBatch(
        id="8823717160934178816",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id=input_file_id,
        object="batch",
        status=status,
    ).model_dump_json()


def _unmanaged_bedrock_file_object(
    input_file_id=(
        "s3://bucket/litellm-bedrock-files-us.anthropic.claude-sonnet-4-20250514-v1-0"
        "-74b61828-9191-4d80-addb-5a0f9ab0ec6a.jsonl"
    ),
    status="validating",
):
    """A LiteLLMBatch JSON blob shaped like what gets stored for an unmanaged Bedrock
    batch (raw s3:// input_file_id, ARN unified_object_id)."""
    from litellm.types.utils import LiteLLMBatch

    return LiteLLMBatch(
        id="arn:aws:bedrock:us-east-1:298249409318:model-invocation-job/1ofb47x17jua",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id=input_file_id,
        object="batch",
        status=status,
    ).model_dump_json()


class TestCheckBatchCost:
    """Test suite for CheckBatchCost class"""

    @pytest.fixture
    def mock_prisma_client(self):
        client = MagicMock()
        client.db = MagicMock()
        client.db.litellm_managedobjecttable = MagicMock()
        client.db.litellm_usertable = MagicMock()
        return client

    @pytest.fixture
    def mock_proxy_logging_obj(self):
        mock = MagicMock()
        mock.get_proxy_hook.return_value = None
        return mock

    @pytest.fixture
    def mock_llm_router(self):
        return MagicMock()


class TestUnmanagedVertexRouting:
    """Routing of unmanaged Vertex batches whose unified_object_id is a raw provider job id."""


    def _job(self, file_object=None):
        job = MagicMock()
        job.unified_object_id = "8823717160934178816"
        job.file_object = file_object if file_object is not None else _unmanaged_vertex_file_object()
        job.created_at = datetime.now(timezone.utc)
        return job


    def _vertex_deployment(self):
        deployment = MagicMock()
        deployment.litellm_params.custom_llm_provider = "vertex_ai"
        deployment.litellm_params.model = "vertex_ai/gemini-2.5-flash"
        return deployment


    def _two_team_deployments(self):
        """Two Vertex deployments sharing the base model, team A listed first."""
        return [
            {
                "model_name": f"gemini-2.5-flash-team-{team}",
                "litellm_params": {"model": "vertex_ai/gemini-2.5-flash", "custom_llm_provider": "vertex_ai"},
                "model_info": {"id": f"deploy-team-{team}"},
            }
            for team in ("a", "b")
        ]


class TestUnmanagedBedrockRouting:
    """Routing of unmanaged Bedrock batches whose unified_object_id is a raw model-invocation-job ARN."""

    _ARN = "arn:aws:bedrock:us-east-1:298249409318:model-invocation-job/1ofb47x17jua"


    def _job(self, file_object=None):
        job = MagicMock()
        job.unified_object_id = self._ARN
        job.file_object = file_object if file_object is not None else _unmanaged_bedrock_file_object()
        job.created_at = datetime.now(timezone.utc)
        return job

    def _bedrock_deployment(self):
        deployment = MagicMock()
        deployment.litellm_params.custom_llm_provider = "bedrock"
        deployment.litellm_params.model = "bedrock/us.anthropic.claude-sonnet-4-20250514-v1:0"
        return deployment


class TestManagedOutputFileIdEncodesPublicModelGroup:
    """LIT-4964 regression: the unified output file id created by the background poller must
    encode the public model group as ``target_model_names``, not the provider model.

    Key model-access checks resolve a managed file id back to a model via ``target_model_names``,
    so encoding the provider model (e.g. ``gpt-5.5``) makes
    ``GET /v1/files/{output_file_id}/content`` fail for every key.
    """

    _PUBLIC_MODEL_GROUP = "gpt-5-batch"
    _RAW_OUTPUT_FILE_ID = "file-batch-output-abc123"

    @staticmethod
    def _managed_input_file_id(model_group: str) -> str:
        import base64

        unified_id = (
            "litellm_proxy:application/octet-stream;unified_id,c4843482-b176-4901-8292-7523fd0f2c6e;"
            f"target_model_names,{model_group}"
        )
        return base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")

    def _job(self, input_file_id: str) -> MagicMock:
        from litellm.types.utils import LiteLLMBatch

        job = MagicMock()
        job.id = "job-lit-4964"
        job.unified_object_id = "dW5pZmllZF9iYXRjaF9pZA=="
        job.created_by = "user-1"
        job.team_id = None
        job.file_object = LiteLLMBatch(
            id="batch-456",
            completion_window="24h",
            created_at=1,
            endpoint="/v1/chat/completions",
            input_file_id=input_file_id,
            object="batch",
            status="completed",
        ).model_dump_json()
        return job


class TestBatchCostAttribution:
    """CheckBatchCost rebuilds the creator's spend metadata from the managed-object row so
    the batch-cost log is attributed like a non-batch request."""

    def _prisma(self, key_row=None, team_row=None, user_row=None):
        prisma = MagicMock()
        prisma.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=key_row)
        prisma.db.litellm_teamtable.find_unique = AsyncMock(return_value=team_row)
        prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=user_row)
        return prisma


    def _job(self, **overrides):
        from types import SimpleNamespace

        fields = {
            "created_by": "alice",
            "team_id": "team-alpha",
            "api_key": "hash-alice",
            "request_tags": ["env:prod"],
        }
        fields.update(overrides)
        return SimpleNamespace(unified_object_id="uoi", **fields)


class TestPollPageStarvation:
    """LIT-5462 regression: a row that can never be costed used to keep its slot in the
    MAX_OBJECTS_PER_POLL_CYCLE page forever, so once enough of them accumulated no newer
    batch was ever polled or costed."""


    def _prisma(self, jobs):
        prisma = MagicMock()
        prisma.db.litellm_managedobjecttable.update_many = AsyncMock(return_value=0)
        prisma.db.litellm_managedobjecttable.update = AsyncMock()
        prisma.db.litellm_managedobjecttable.find_many = AsyncMock(return_value=jobs)
        prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
        return prisma

    def _job(self, job_id, unified_object_id):
        job = MagicMock()
        job.id = job_id
        job.unified_object_id = unified_object_id
        job.created_by = "user-1"
        job.created_at = _NOW
        return job

    @staticmethod
    def _encode(unified_id: str) -> str:
        import base64

        return base64.urlsafe_b64encode(unified_id.encode()).decode().rstrip("=")


    def _unbilled_rows(self, ages: dict[str, timedelta]) -> tuple[SimpleNamespace, ...]:
        now: Final = _NOW
        return tuple(
            SimpleNamespace(
                id=f"job-{name}",
                unified_object_id=self._encode(f"litellm_proxy;model_id:model-123;llm_batch_id:batch_{name}"),
                created_by="user-1",
                created_at=now - age,
                updated_at=now,
                status="in_progress",
                file_object={},
            )
            for name, age in ages.items()
        )


class _FakeManagedObjectPages:
    """A LiteLLM_ManagedObjectTable double over several unbilled rows that pages them the way Postgres would:
    inside the lane's created_at window, after the keyset cursor, in created_at then id order, take at most."""

    def __init__(self, rows: tuple[SimpleNamespace, ...]) -> None:
        self.rows = rows
        self.loaded: list[str] = []
        self.find_many = AsyncMock(side_effect=self._find_many)
        self.find_first = AsyncMock(return_value=None)
        self.update_many = AsyncMock(return_value=0)
        self.update = AsyncMock()

    @staticmethod
    def _selected(row: SimpleNamespace, where: Mapping[str, object]) -> bool:
        window: Final = where["created_at"]
        cursor: Final = where.get("OR")
        unified_object_id: Final = where.get("unified_object_id", {"startswith": ""})
        return (
            row.unified_object_id.startswith(unified_object_id["startswith"])
            and row.created_at <= window["lte"]
            and ("gt" not in window or row.created_at > window["gt"])
            and (
                cursor is None
                or row.created_at > cursor[0]["created_at"]["gt"]
                or (row.created_at == cursor[1]["created_at"] and row.id > cursor[1]["id"]["gt"])
            )
        )

    async def _find_many(
        self, *, where: Mapping[str, object], take: int, order: Sequence[Mapping[str, str]]
    ) -> tuple[SimpleNamespace, ...]:
        selected: Final = (row for row in self.rows if self._selected(row, where))
        page: Final = tuple(sorted(selected, key=lambda row: (row.created_at, row.id))[:take])
        self.loaded.extend(row.id for row in page)
        return page


class _FakeManagedObjectRow:
    """One managed batch row the provider has finished but nothing has costed yet."""

    def __init__(self):
        self.id = "job-claim-1"
        self.unified_object_id = _CLAIM_UNIFIED_BATCH_ID
        self.model_object_id = "batch-456"
        self.file_purpose = "batch"
        self.status = "in_progress"
        self.batch_processed = False
        self.created_by = "user-1"
        self.team_id = None
        self.api_key = None
        self.request_tags = None
        self.created_at = datetime(9999, 1, 1, tzinfo=timezone.utc)
        self.updated_at = datetime(2000, 1, 1, tzinfo=timezone.utc)
        self.file_object = json.dumps(
            {
                "id": "batch-456",
                "status": "in_progress",
                "input_file_id": "file-input-1",
                "output_file_id": _CLAIM_OUTPUT_FILE_ID,
            }
        )


class _FakeManagedObjectTable:
    """A LiteLLM_ManagedObjectTable double backed by one real, mutable row.

    It honours the batch_processed and status filters and the deletion guard's created_at cutoff, so the
    poller's compare-and-swap and the managed-files deletion guard both read the state a shared Postgres row
    would give them. The poll lanes' created_at windows are ignored, so every lane sees the row, and each
    read hands back a snapshot, so a write that lands mid-cycle is invisible to the row the poller holds.
    Writes journal "claim" or "release" when they flip batch_processed, "expire" when they mark the row
    stale_expired, and "finalize" otherwise.
    """

    def __init__(self, row: _FakeManagedObjectRow, journal: list):
        self.row = row
        self.journal = journal
        self.loaded: list[str] = []
        self.update_many = AsyncMock(side_effect=self._update_many)
        self.update = AsyncMock(side_effect=self._update)
        self.find_many = AsyncMock(side_effect=self._find_many)
        self.find_first = AsyncMock(return_value=None)

    def _matches(self, where: dict) -> bool:
        for key, value in where.items():
            if key == "created_at":
                if "gte" in value and not self.row.created_at >= value["gte"]:
                    return False
                continue
            if key == "unified_object_id":
                if not self.row.unified_object_id.startswith(value["startswith"]):
                    return False
                continue
            if key == "status":
                if self.row.status in value.get("not_in", []):
                    return False
                if "in" in value and self.row.status not in value["in"]:
                    return False
            elif getattr(self.row, key) != value:
                return False
        return True

    async def _update_many(self, *, where: dict, data: dict) -> int:
        if not self._matches(where):
            return 0
        if "batch_processed" in data:
            self.journal.append("claim" if data["batch_processed"] else "release")
        elif data.get("status") == "stale_expired":
            self.journal.append("expire")
        else:
            self.journal.append("finalize")
        for key, value in data.items():
            setattr(self.row, key, value)
        return 1

    async def _update(self, *, where: dict, data: dict) -> None:
        self.journal.append("finalize")
        for key, value in data.items():
            setattr(self.row, key, value)

    async def _find_many(self, *, where: dict, take=None, order=None) -> list:
        if not self._matches(where):
            return []
        self.loaded.append(self.row.id)
        return [copy(self.row)]


class TestMultiPodBatchCostClaim:
    """LIT-4827 regression: every pod and uvicorn worker schedules its own poller against
    the shared LiteLLM_ManagedObjectTable, so a completed batch must be claimed atomically
    before its cost is logged. Without the claim two pods select the same row in one window
    and both write an aretrieve_batch spend log for it, double counting the spend.

    The claim sits immediately before the spend-log write rather than before the results
    fetch, because batch_processed is also what keeps an unbilled row selectable by later
    poll cycles and what blocks deletion of the files the fetch reads."""


    @staticmethod
    def _prisma(row: _FakeManagedObjectRow, journal: list):
        prisma = MagicMock()
        prisma.db.litellm_managedobjecttable = _FakeManagedObjectTable(row, journal)
        prisma.db.litellm_managedfiletable.find_many = AsyncMock(return_value=[])
        prisma.db.litellm_managedfiletable.find_first = AsyncMock(return_value=None)
        prisma.db.litellm_usertable.find_unique = AsyncMock(return_value=None)
        prisma.db.litellm_verificationtoken.find_unique = AsyncMock(return_value=None)
        return prisma

    @staticmethod
    def _router():
        from litellm.types.utils import LiteLLMBatch

        response: Final = LiteLLMBatch(
            id="batch-456",
            status="completed",
            output_file_id=_CLAIM_OUTPUT_FILE_ID,
            error_file_id=None,
            created_at=1,
            completed_at=2,
            completion_window="24h",
            endpoint="/v1/chat/completions",
            input_file_id="file-input-1",
            object="batch",
        )

        deployment = MagicMock()
        deployment.litellm_params.custom_llm_provider = "openai"
        deployment.litellm_params.model = "gpt-4"
        deployment.model_info.model_dump.return_value = {}

        router = MagicMock()
        router.aretrieve_batch = AsyncMock(return_value=response)
        router.registry.return_value.credentials = MagicMock(return_value={"api_key": "sk-test"})
        router.registry.return_value.deployment = MagicMock(return_value=deployment)
        return router

    @staticmethod
    @contextmanager
    def _billing_patches(journal: list, during_fetch=None, bill_error=None):
        """Patch the cost path a batch runs through, journalling the results fetch and the
        spend-log write. during_fetch runs while the output file is being read, which is
        the window an interrupted worker or a concurrent file deletion lands in."""
        file_content = MagicMock()
        file_content.content = b'{"id":"req-1"}'

        async def _afile_content(**kwargs):
            journal.append("fetch")
            if during_fetch is not None:
                await during_fetch()
            return file_content

        async def _bill(**kwargs):
            journal.append("bill")
            if bill_error is not None:
                raise bill_error

        def _is_b64(file_id):
            if file_id == _CLAIM_UNIFIED_BATCH_ID:
                return "llm_model_id,model-123;llm_batch_id,batch-456;"
            return False

        logging_obj = MagicMock()
        logging_obj.async_success_handler = AsyncMock(side_effect=_bill)

        with (
            patch(_IS_B64, side_effect=_is_b64),
            patch(
                "litellm.proxy.openai_files_endpoints.common_utils.get_model_id_from_unified_batch_id",
                return_value="model-123",
            ),
            patch(
                "litellm.proxy.openai_files_endpoints.common_utils.get_batch_id_from_unified_batch_id",
                return_value="batch-456",
            ),
            patch("litellm.files.main.afile_content", new=AsyncMock(side_effect=_afile_content)),
            patch(
                "litellm.batches.batch_utils.get_file_content_as_dictionary",
                return_value=[{"id": "req-1"}],
            ),
            patch(
                "litellm.batches.batch_utils.calculate_batch_cost_and_usage",
                new_callable=AsyncMock,
                return_value=_batch_cost_result(
                    0.01, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}, ["gpt-4"]
                ),
            ),
            patch(
                "litellm.litellm_core_utils.get_llm_provider_logic.get_llm_provider",
                return_value=("gpt-4", "openai", None, None),
            ),
            patch("litellm.litellm_core_utils.litellm_logging.Logging", return_value=logging_obj),
        ):
            yield logging_obj


    @staticmethod
    def _claim_calls(prisma) -> list:
        return [
            call.kwargs
            for call in prisma.db.litellm_managedobjecttable.update_many.call_args_list
            if "id" in call.kwargs["where"]
        ]


class TestBatchLineItemsFromThePoller:
    """When batch_line_item_callbacks is set, the poller hands every line of a finished batch to those loggers
    once the batch is billed and retired, in the background, so a slow, hung or failing sink never unbills, re-polls
    or holds up a batch."""

    _INPUT = b'{"custom_id":"ok-1","body":{"messages":[{"role":"user","content":"hi"}]}}\n'
    _OUTPUT = (
        b'{"custom_id":"ok-1","response":{"status_code":200,"body":{"model":"gpt-4",'
        b'"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}}}\n'
    )
    _ERROR = b'{"custom_id":"ok-1","response":{"status_code":400,"body":{"error":{"message":"expired"}}}}\n'

    @staticmethod
    def _recording_logger(journal: list, error: Exception | None = None):
        from litellm.integrations.custom_logger import CustomLogger

        class _Recorder(CustomLogger):
            def __init__(self):
                super().__init__()
                self.payloads = []

            async def async_log_batch_line_items(self, payload):
                journal.append("lines")
                self.payloads.append(payload)
                if error is not None:
                    raise error

        return _Recorder()

    @staticmethod
    def _setup(journal: list, *, status="completed", output_file_id=_CLAIM_OUTPUT_FILE_ID, error_file_id=None):
        row = _FakeManagedObjectRow()
        prisma = TestMultiPodBatchCostClaim._prisma(row, journal)
        router = TestMultiPodBatchCostClaim._router()
        response = router.aretrieve_batch.return_value
        response.status = status
        response.output_file_id = output_file_id
        response.error_file_id = error_file_id
        response.input_file_id = "file-input-1"
        return row, TestMultiPodBatchCostClaim._instance(prisma, router)

    @staticmethod
    async def _stored(instance) -> None:
        """Wait for the line items the poll handed to the background."""
        await asyncio.gather(*instance._line_item_stores)

    @classmethod
    @contextmanager
    def _provider(cls, journal: list[str], missing_file_error: Exception | None = None) -> Iterator[None]:
        """The provider's batch files by id, and a spend-log writer that journals each write. Reading any other
        file raises missing_file_error, or the NotFoundError OpenAI answers with."""
        files = {"file-input-1": cls._INPUT, _CLAIM_OUTPUT_FILE_ID: cls._OUTPUT, "file-err-1": cls._ERROR}

        async def _afile_content(**kwargs):
            journal.append(f"read {kwargs['file_id']}")
            if kwargs["file_id"] not in files and missing_file_error is not None:
                raise missing_file_error
            if kwargs["file_id"] not in files:
                from litellm.exceptions import NotFoundError

                raise NotFoundError(
                    message=f"No file found with id '{kwargs['file_id']}'.", model="gpt-4", llm_provider="openai"
                )
            content = MagicMock()
            content.content = files[kwargs["file_id"]]
            return content

        def _is_b64(file_id):
            if file_id == _CLAIM_UNIFIED_BATCH_ID:
                return "llm_model_id,model-123;llm_batch_id,batch-456;"
            return False

        logging_obj = MagicMock()
        logging_obj.async_success_handler = AsyncMock(side_effect=lambda **kwargs: journal.append("bill"))
        with (
            patch(_IS_B64, side_effect=_is_b64),
            patch(
                "litellm.proxy.openai_files_endpoints.common_utils.get_model_id_from_unified_batch_id",
                return_value="model-123",
            ),
            patch(
                "litellm.proxy.openai_files_endpoints.common_utils.get_batch_id_from_unified_batch_id",
                return_value="batch-456",
            ),
            patch("litellm.files.main.afile_content", new=AsyncMock(side_effect=_afile_content)),
            patch("litellm.litellm_core_utils.litellm_logging.Logging", return_value=logging_obj),
        ):
            yield

    @pytest.mark.asyncio
    async def test_lines_reach_the_callbacks_after_the_claimed_batch_is_billed_and_retired(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == [
            f"read {_CLAIM_OUTPUT_FILE_ID}",
            "claim",
            "bill",
            f"read {_CLAIM_OUTPUT_FILE_ID}",
            "read file-input-1",
            "lines",
        ]
        (payload,) = logger.payloads
        assert payload["batch_id"] == _CLAIM_UNIFIED_BATCH_ID
        assert payload["finished_at"] == 2
        assert payload["part"] == 0
        (line,) = payload["lines"]
        assert (line["custom_id"], line["status"]) == ("ok-1", "success")
        assert line["usage"] == {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        assert line["metadata"]["user_api_key_user_id"] == "user-1"
        assert row.batch_processed is True

    @pytest.mark.asyncio
    async def test_the_lines_are_priced_off_the_event_loop(self, monkeypatch):
        import threading

        import litellm
        from litellm.batches import batch_line_items

        journal: list = []
        row, instance = self._setup(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (self._recording_logger(journal),))
        price = batch_line_items._line_item
        threads = []

        def _price(*args):
            threads.append(threading.current_thread())
            return price(*args)

        monkeypatch.setattr(batch_line_items, "_line_item", _price)
        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal[-1] == "lines"
        (thread,) = threads
        assert thread is not threading.main_thread()

    @pytest.mark.asyncio
    async def test_a_creator_that_cannot_be_looked_up_gets_lines_without_bodies(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        row.api_key = sha256(b"sk-deleted-key").hexdigest()
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        (payload,) = logger.payloads
        assert [(line["request"], line["response"]) for line in payload["lines"]] == [(None, None)]
        assert "read file-input-1" not in journal

    @pytest.mark.asyncio
    async def test_a_creator_with_logging_on_gets_the_request_and_response(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        row.api_key = "cli-session-user-1"
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        monkeypatch.setattr(litellm, "turn_off_message_logging", False)

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal[-4:] == ["bill", f"read {_CLAIM_OUTPUT_FILE_ID}", "read file-input-1", "lines"]
        ((line,),) = [payload["lines"] for payload in logger.payloads]
        assert line["request"] == json.loads(self._INPUT)
        assert line["response"] == json.loads(self._OUTPUT)

    @pytest.mark.asyncio
    async def test_a_failing_sink_leaves_the_batch_billed_and_retired(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        monkeypatch.setattr(
            litellm, "batch_line_item_callbacks", (self._recording_logger(journal, RuntimeError("bucket gone")),)
        )

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert [step for step in journal if not step.startswith("read")] == ["claim", "bill", "lines"]
        assert row.batch_processed is True
        assert row.status == "complete"

    @pytest.mark.asyncio
    async def test_without_callbacks_only_the_output_file_is_read(self, monkeypatch):
        import litellm

        journal: list = []
        _, instance = self._setup(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", ())

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == [f"read {_CLAIM_OUTPUT_FILE_ID}", "claim", "bill"]

    @pytest.mark.asyncio
    async def test_a_batch_where_every_line_failed_sends_its_error_lines_after_it_is_retired(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal, status="expired", output_file_id=None, error_file_id="file-err-1")
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == ["claim", "read file-err-1", "read file-input-1", "lines"]
        (payload,) = logger.payloads
        assert [(line["custom_id"], line["status"], line["response_cost"]) for line in payload["lines"]] == [
            ("ok-1", "failure", 0.0)
        ]
        assert row.batch_processed is True

    @pytest.mark.asyncio
    async def test_a_batch_retired_with_nothing_billable_reads_its_input_file_by_the_id_the_provider_reported(
        self, monkeypatch
    ):
        import litellm

        journal: list = []
        _, instance = self._setup(journal, status="expired", output_file_id=None, error_file_id="file-err-1")
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        async def _persist_managed_ids(*, response, **_):
            response.input_file_id = "managed-id-of-the-copy-on-another-deployment"

        with (
            self._provider(journal),
            patch(
                "litellm.proxy.openai_files_endpoints.common_utils.ensure_batch_response_managed_file_ids",
                new=AsyncMock(side_effect=_persist_managed_ids),
            ),
        ):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == ["claim", "read file-err-1", "read file-input-1", "lines"]
        ((line,),) = [payload["lines"] for payload in logger.payloads]
        assert line["request"] == json.loads(self._INPUT)

    @pytest.mark.asyncio
    async def test_a_batch_whose_files_hold_no_readable_line_sends_no_lines(self, monkeypatch):
        import litellm

        journal: list = []
        _, instance = self._setup(journal, status="expired", output_file_id=None, error_file_id="file-err-1")
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        monkeypatch.setattr(type(self), "_ERROR", b"not json\n")

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == ["claim", "read file-err-1", "read file-input-1"]
        assert logger.payloads == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("database_error", [False, True])
    async def test_a_batch_that_could_not_be_retired_sends_no_lines_until_it_is(
        self, monkeypatch: pytest.MonkeyPatch, database_error: bool
    ) -> None:
        import litellm

        journal: list = []
        row, instance = self._setup(journal, status="expired", output_file_id=None, error_file_id="file-err-1")
        instance.prisma_client.db.litellm_managedobjecttable.update_many = AsyncMock(
            side_effect=RuntimeError("db down") if database_error else None, return_value=0
        )
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == []
        assert logger.payloads == []
        assert row.batch_processed is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize("has_batch_processed_column, stored", [(True, 1), (False, 0)])
    async def test_a_billed_batch_that_could_not_be_marked_complete_sends_lines_only_if_its_claim_retired_it(
        self, monkeypatch, has_batch_processed_column, stored
    ):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        instance._has_batch_processed_column = has_batch_processed_column
        instance.prisma_client.db.litellm_managedobjecttable.update = AsyncMock(side_effect=RuntimeError("db down"))
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal.count("bill") == 1
        assert len(logger.payloads) == stored

    @pytest.mark.asyncio
    async def test_a_batch_whose_output_file_is_gone_still_sends_its_error_lines_after_it_is_retired(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal, output_file_id="file-out-deleted", error_file_id="file-err-1")
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == ["read file-out-deleted", "claim", "read file-err-1", "read file-input-1", "lines"]
        (payload,) = logger.payloads
        assert [(line["custom_id"], line["status"]) for line in payload["lines"]] == [("ok-1", "failure")]
        assert row.batch_processed is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status_code", "missing_object", "retired"),
        (
            (404, "bucket/job-1/predictions.jsonl", True),
            (404, "bucket/job-2/predictions.jsonl", False),
            (500, "bucket/job-1/predictions.jsonl", False),
        ),
    )
    async def test_a_storage_404_for_the_output_object_retires_the_batch_unbilled(
        self, status_code: int, missing_object: str, retired: bool
    ) -> None:
        """Vertex AI reports a deleted gs:// output as a VertexAIError 404 that names the object without its
        scheme, and no later poll can read that object either."""
        from litellm.llms.vertex_ai.common_utils import VertexAIError

        journal: list[str] = []
        row, instance = self._setup(journal, output_file_id="gs://bucket/job-1/predictions.jsonl")
        missing: Final = VertexAIError(status_code=status_code, message=f"No such object: {missing_object}")

        with self._provider(journal, missing_file_error=missing):
            await instance.check_batch_cost()

        assert row.batch_processed is retired
        assert "bill" not in journal

    @pytest.mark.asyncio
    async def test_a_terminal_batch_with_no_lines_sends_nothing(self, monkeypatch):
        import litellm

        journal: list = []
        _, instance = self._setup(journal, status="failed", output_file_id=None, error_file_id=None)
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == ["claim"]
        assert logger.payloads == []

    @pytest.mark.asyncio
    async def test_a_hung_sink_never_holds_up_billing_and_retiring_the_batch(self, monkeypatch):
        import litellm
        from litellm.integrations.custom_logger import CustomLogger

        journal: list = []
        row, instance = self._setup(journal)
        released = asyncio.Event()

        class _HungSink(CustomLogger):
            async def async_log_batch_line_items(self, payload):
                journal.append("lines started")
                await released.wait()
                journal.append("lines")

        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (_HungSink(),))

        async def _sink_started():
            while "lines started" not in journal:
                await asyncio.sleep(0)

        with self._provider(journal):
            await asyncio.wait_for(instance.check_batch_cost(), timeout=5)
            await asyncio.wait_for(_sink_started(), timeout=5)
            billed_while_hung = (row.batch_processed, row.status, list(journal))
            released.set()
            await self._stored(instance)

        assert billed_while_hung == (
            True,
            "complete",
            [
                f"read {_CLAIM_OUTPUT_FILE_ID}",
                "claim",
                "bill",
                f"read {_CLAIM_OUTPUT_FILE_ID}",
                "read file-input-1",
                "lines started",
            ],
        )
        assert journal[-1] == "lines"

    @pytest.mark.asyncio
    async def test_lines_are_dropped_with_an_error_while_a_poll_cycle_of_batches_is_still_waiting(
        self, monkeypatch, caplog
    ):
        import litellm
        from litellm.constants import MAX_OBJECTS_PER_POLL_CYCLE

        journal: list = []
        row, instance = self._setup(journal)
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        waiting = [asyncio.create_task(asyncio.sleep(3600)) for _ in range(MAX_OBJECTS_PER_POLL_CYCLE)]
        instance._line_item_stores.update(waiting)

        try:
            with self._provider(journal), caplog.at_level(logging.ERROR):
                await instance.check_batch_cost()
        finally:
            for task in waiting:
                task.cancel()

        assert logger.payloads == []
        assert row.batch_processed is True
        assert f"so the line items of batch batch-456 (job {row.id}) were not stored" in caplog.text

    @pytest.mark.asyncio
    async def test_batches_store_their_lines_one_at_a_time_in_the_order_they_were_retired(self, monkeypatch):
        import litellm

        journal: list = []
        _, instance = self._setup(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (self._recording_logger(journal),))
        running: list = []

        async def _store(job, response, model_id, batch_id, *, billed):
            running.append(batch_id)
            journal.append(f"start {batch_id} with {len(running)} running")
            await asyncio.sleep(0.01)
            running.remove(batch_id)

        monkeypatch.setattr(instance, "_store_batch_line_items", _store)
        for batch_id in ("batch-a", "batch-b", "batch-c"):
            instance._store_batch_line_items_in_background(MagicMock(), MagicMock(), "model-123", batch_id, billed=True)
        await self._stored(instance)

        assert journal == [f"start batch-{name} with 1 running" for name in "abc"]

    @pytest.mark.asyncio
    async def test_lines_are_stored_only_once_the_poll_has_billed_and_retired_every_batch_it_found(self, monkeypatch):
        import litellm

        journal: list = []
        _, instance = self._setup(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (self._recording_logger(journal),))

        find_jobs: Final = instance._find_jobs

        async def _an_earlier_batch_waits_to_store_its_lines(where: Mapping[str, object]) -> Sequence[object]:
            instance._store_batch_line_items_in_background(
                MagicMock(), MagicMock(), "model-123", "batch-earlier", billed=True
            )
            await asyncio.sleep(0.01)
            return await find_jobs(where)

        async def _store(job, response, model_id, batch_id, *, billed):
            journal.append(f"store {batch_id}")

        monkeypatch.setattr(instance, "_find_jobs", _an_earlier_batch_waits_to_store_its_lines)
        monkeypatch.setattr(instance, "_store_batch_line_items", _store)
        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == [
            f"read {_CLAIM_OUTPUT_FILE_ID}",
            "claim",
            "bill",
            "store batch-earlier",
            "store batch-456",
        ]

    @pytest.mark.asyncio
    async def test_an_output_file_that_cannot_be_read_again_leaves_the_batch_billed_and_stores_nothing(
        self, monkeypatch, caplog
    ):
        import litellm
        from litellm.batches import batch_utils
        from litellm.exceptions import NotFoundError

        journal: list = []
        row, instance = self._setup(journal)
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        fetch = batch_utils.fetch_batch_managed_file_content

        async def _output_gone_after_billing(file_id, **kwargs):
            if file_id == _CLAIM_OUTPUT_FILE_ID:
                raise NotFoundError(message="No file found.", model="gpt-4", llm_provider="openai")
            return await fetch(file_id, **kwargs)

        monkeypatch.setattr(batch_utils, "fetch_batch_managed_file_content", _output_gone_after_billing)
        with self._provider(journal), caplog.at_level(logging.ERROR):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == [f"read {_CLAIM_OUTPUT_FILE_ID}", "claim", "bill"]
        assert logger.payloads == []
        assert (row.batch_processed, row.status) == (True, "complete")
        assert f"the line items of batch batch-456 (job {row.id}) were not stored" in caplog.text

    @pytest.mark.asyncio
    async def test_a_deployment_removed_before_the_lines_are_stored_leaves_the_batch_billed_and_logs_an_error(
        self, monkeypatch, caplog
    ):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        deployment = instance.llm_router.registry.return_value.deployment.return_value
        instance.llm_router.registry.return_value.deployment = MagicMock(
            side_effect=lambda _model_id: None if instance._poll_idle.is_set() else deployment
        )

        with self._provider(journal), caplog.at_level(logging.ERROR):
            await instance.check_batch_cost()
            await self._stored(instance)

        assert journal == [f"read {_CLAIM_OUTPUT_FILE_ID}", "claim", "bill"]
        assert logger.payloads == []
        assert (row.batch_processed, row.status) == (True, "complete")
        assert f"the line items of batch batch-456 (job {row.id}) were not stored" in caplog.text


    @pytest.mark.asyncio
    async def test_an_oauth2_creators_token_reaches_the_callbacks_only_as_its_hash(self, monkeypatch):
        import litellm

        journal: list = []
        row, instance = self._setup(journal)
        row.api_key = "ya29.opaque-oauth2-access-token"
        logger = self._recording_logger(journal)
        monkeypatch.setattr(litellm, "batch_line_item_callbacks", (logger,))
        monkeypatch.setattr(litellm, "turn_off_message_logging", False)

        with self._provider(journal):
            await instance.check_batch_cost()
            await self._stored(instance)

        (payload,) = logger.payloads
        (line,) = payload["lines"]
        assert line["metadata"]["user_api_key_hash"] == sha256(b"ya29.opaque-oauth2-access-token").hexdigest()
        assert line["request"] == json.loads(self._INPUT)
        assert "ya29.opaque-oauth2-access-token" not in json.dumps(payload)


class TestCreatorTurnedOffMessageLogging:
    """Batch line items drop the request and response when the creating key or team turned off message logging,
    when the proxy did, or when the creator can no longer be read."""


    @staticmethod
    def _job(api_key=sha256(b"sk-alice").hexdigest(), team_id=None, created_by="alice", creator_billing_context=None):
        from types import SimpleNamespace

        return SimpleNamespace(
            id="job-1",
            api_key=api_key,
            team_id=team_id,
            created_by=created_by,
            creator_billing_context=creator_billing_context,
        )

    @staticmethod
    def _logging(value: str) -> dict:
        return {
            "logging": [
                {
                    "callback_name": "s3_v2",
                    "callback_type": "success",
                    "callback_vars": {"turn_off_message_logging": value},
                }
            ]
        }


_PAST_THE_STALENESS_CUTOFF: Final = timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS, microseconds=1)
_INSIDE_THE_STALENESS_CUTOFF: Final = timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS)


def _provider_batch(status: str) -> LiteLLMBatch:
    return LiteLLMBatch(
        id="batch-456",
        status=status,
        output_file_id=None,
        error_file_id=None,
        created_at=1,
        completion_window="24h",
        endpoint="/v1/chat/completions",
        input_file_id="file-input-1",
        object="batch",
    )


@pytest.mark.asyncio
async def test_an_unbilled_batch_past_the_staleness_cutoff_no_longer_blocks_deleting_its_input_file() -> None:
    row: Final = _FakeManagedObjectRow()
    row.status = "completed"
    row.created_at = _NOW - _PAST_THE_STALENESS_CUTOFF
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])

    await TestMultiPodBatchCostClaim._run_deletion_guard(prisma, "file-input-1")

    assert row.batch_processed is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("age", "file_field", "file_id"),
    (
        (_INSIDE_THE_STALENESS_CUTOFF, "input_file_id", "file-input-1"),
        (_PAST_THE_STALENESS_CUTOFF, "output_file_id", _CLAIM_OUTPUT_FILE_ID),
        (_PAST_THE_STALENESS_CUTOFF, "error_file_id", "file-error-1"),
    ),
    ids=("input_inside_the_cutoff", "output_past_the_cutoff", "error_past_the_cutoff"),
)
async def test_an_unbilled_batch_still_blocks_deleting_a_file_its_cost_may_need(
    age: timedelta, file_field: str, file_id: str
) -> None:
    row: Final = _FakeManagedObjectRow()
    row.status = "completed"
    row.created_at = _NOW - age
    row.file_object = json.dumps({"id": "batch-456", "status": "completed", file_field: file_id})
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])

    with pytest.raises(HTTPException) as refused:
        await TestMultiPodBatchCostClaim._run_deletion_guard(prisma, file_id)

    assert refused.value.status_code == 400


@pytest.mark.asyncio
async def test_a_stale_expired_batch_no_longer_blocks_deleting_its_output_file() -> None:
    row: Final = _FakeManagedObjectRow()
    row.status = "stale_expired"
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])

    await TestMultiPodBatchCostClaim._run_deletion_guard(prisma, _CLAIM_OUTPUT_FILE_ID)

    assert row.status == "stale_expired"


_A_REJECTED_KEY: Final = litellm.AuthenticationError(message="invalid api key", llm_provider="openai", model="gpt-4")


class _FakeManagedObjectTableWithoutBatchProcessed(_FakeManagedObjectTable):
    async def _find_many(self, *, where: dict, take=None, order=None) -> list:
        if "batch_processed" in where:
            raise RuntimeError('column "batch_processed" does not exist')
        return await super()._find_many(where=where, take=take, order=order)


async def _a_vertex_job_that_no_longer_exists(
    *, model: str, batch_id: str, litellm_metadata: Mapping[str, object]
) -> LiteLLMBatch:
    from litellm.llms.vertex_ai.common_utils import VertexAIError

    raise VertexAIError(
        status_code=404,
        message='Error: 404 {"error":{"code":404,"message":"The BatchPredictionJob does not exist.","status":"NOT_FOUND"}}',
    )


async def _a_finished_batch_whose_output_never_appeared(
    *, model: str, batch_id: str, litellm_metadata: Mapping[str, object]
) -> LiteLLMBatch:
    return _provider_batch("completed")


async def _an_output_file_the_key_cannot_read() -> None:
    raise litellm.PermissionDeniedError(
        message="forbidden",
        llm_provider="openai",
        model="gpt-4",
        response=httpx.Response(403, request=httpx.Request("GET", "https://api.openai.com/v1/files")),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("progress", ["claimed", "refreshed"])
async def test_stale_retirement_lands_unless_another_pod_claimed_the_row(progress: str) -> None:
    """A client GET that rewrote the row while the poller held it moves updated_at but leaves the batch unbilled,
    so the retirement still lands."""
    row: Final = _FakeManagedObjectRow()
    selected: Final = copy(row)
    if progress == "claimed":
        row.batch_processed = True
    row.updated_at = datetime(2000, 1, 2, tzinfo=timezone.utc)
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])
    poller: Final = TestMultiPodBatchCostClaim._instance(prisma, TestMultiPodBatchCostClaim._router())

    await poller._retire_job(selected, "provider batch disappeared")

    assert row.batch_processed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("progress", "finalized", "expected_status"), [("claimed", False, "in_progress"), ("refreshed", True, "failed")]
)
async def test_stale_terminal_response_lands_unless_another_pod_claimed_the_row(
    progress: str, finalized: bool, expected_status: str
) -> None:
    from litellm.types.utils import LiteLLMBatch

    row: Final = _FakeManagedObjectRow()
    selected: Final = copy(row)
    if progress == "claimed":
        row.batch_processed = True
    row.updated_at = datetime(2000, 1, 2, tzinfo=timezone.utc)
    row.file_object = '{"revision":"fresh"}'
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])
    poller: Final = TestMultiPodBatchCostClaim._instance(prisma, TestMultiPodBatchCostClaim._router())
    response: Final = LiteLLMBatch(
        id="batch-456",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="file-input-1",
        object="batch",
        status="failed",
    )

    assert await poller._finalize_unbilled_terminal_job(selected, response) is finalized

    assert row.status == expected_status
    assert row.batch_processed is True


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_permanently_lost_batch_retires_unchanged_row(legacy: bool) -> None:
    row: Final = _FakeManagedObjectRow()
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])
    poller: Final = TestMultiPodBatchCostClaim._instance(prisma, TestMultiPodBatchCostClaim._router())
    poller._has_batch_processed_column = not legacy

    await poller._retire_job(row, "provider batch disappeared")

    assert row.batch_processed is (not legacy)
    assert row.status == ("stale_expired" if legacy else "in_progress")


@pytest.mark.asyncio
async def test_failed_retirement_keeps_batch_available() -> None:
    row: Final = _FakeManagedObjectRow()
    prisma: Final = TestMultiPodBatchCostClaim._prisma(row, [])
    prisma.db.litellm_managedobjecttable.update_many = AsyncMock(side_effect=RuntimeError("database unavailable"))
    poller: Final = TestMultiPodBatchCostClaim._instance(prisma, TestMultiPodBatchCostClaim._router())

    await poller._retire_job(row, "provider batch disappeared")

    assert row.batch_processed is False
    assert row.status == "in_progress"


