"""Order-independent episode statistics for a single reference-phase curriculum."""
from collections import deque


class PhaseCurriculum:
    def __init__(self, phase, minimum_episodes, threshold=.99):
        self.phase = float(phase)
        self.minimum_episodes = int(minimum_episodes)
        self.threshold = float(threshold)
        self.generation = 0
        self.batches = deque()
        self.successes = 0
        self.episodes = 0

    def observe(self, successes, episodes):
        if episodes == 0: return
        if not 0 <= successes <= episodes:
            raise ValueError("Invalid episode counts")
        self.batches.append((int(successes), int(episodes)))
        self.successes += successes; self.episodes += episodes
        # Keep whole completion batches: never pick a lucky suffix by environment ID.
        while self.episodes-self.batches[0][1] >= self.minimum_episodes:
            success, count = self.batches.popleft()
            self.successes -= success; self.episodes -= count

    @property
    def success_rate(self):
        return self.successes/self.episodes if self.episodes else None

    def advance(self, all_environments_observed):
        ready = (all_environments_observed and self.episodes >= self.minimum_episodes
                 and self.success_rate >= self.threshold and self.phase > 0.)
        if ready:
            self.set_phase(max(0., round(self.phase-.05, 8)))
        return bool(ready)

    def set_phase(self, phase):
        self.phase = float(phase)
        self.generation += 1
        self.batches.clear(); self.successes = 0; self.episodes = 0
