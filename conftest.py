import dataclasses
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from interviewmate.config import Settings  # noqa: E402
from interviewmate.service import InterviewService  # noqa: E402

RESUME = (ROOT / "data" / "sample_resume.txt").read_text()
JD = (ROOT / "data" / "sample_jd.txt").read_text()

GOOD = {
    "Python": "Generators are lazy so they yield one value at a time, which keeps memory use low because nothing is stored. You can only iterate once, and the yield keyword pauses the function.",
}


@pytest.fixture
def settings() -> Settings:
    return dataclasses.replace(Settings(), llm_provider="fake", database_url="sqlite://", max_questions=6)


@pytest.fixture
def svc(settings):
    s = InterviewService.from_settings(settings)
    yield s
    s.close()


@pytest.fixture
def texts():
    return RESUME, JD


@pytest.fixture(scope="session")
def pg_url():
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("set TEST_DATABASE_URL to run Postgres integration tests")
    return url
