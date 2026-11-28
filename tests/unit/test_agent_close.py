"""Training must close its vector environment to release subprocess workers."""
from src.agent.agent import SpaceInvaderAgent


class FakeEnv:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def test_close_closes_vec_env():
    agent = SpaceInvaderAgent.__new__(SpaceInvaderAgent)
    agent.vec_env = FakeEnv()

    agent.close()

    assert agent.vec_env.closed
