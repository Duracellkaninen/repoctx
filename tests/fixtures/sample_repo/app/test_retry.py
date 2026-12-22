from app.retry import default_policy


def test_default_policy_waits():
    assert default_policy().total_wait_ms == 300
