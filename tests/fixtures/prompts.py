import pytest


@pytest.fixture
def prompts() -> list[str]:
    """A small prompt set for tests that run models end-to-end."""
    return [
        "After the meeting she decided to",
        "In the morning she went to the",
        "Scientists have long believed that the",
        "He opened the door and saw a",
        "The results of the experiment were",
        "After the storm passed, the town was",
        "Nobody expected that the",
        "The company announced that it would",
    ]
