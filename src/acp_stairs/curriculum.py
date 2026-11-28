"""Per-environment episode-based backward initialization (ACP Table S4)."""
import torch


class EpisodePhaseCurriculum:
    """ACP S4: adjust each finished episode's reset phase, with failure fallback."""
    def __init__(self, num_envs, initial_phase, device, phase_step=.05):
        if not 0 <= initial_phase <= .99 or not 0 < phase_step <= 1:
            raise ValueError("Invalid CSI phase or phase step")
        self.phases = torch.full((num_envs,), float(initial_phase), device=device)
        self.phase_step = phase_step
        self.advanced = self.retreated = self.completed = 0
        self.best = float(initial_phase)
        self.seen = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def observe(self, ids, terminal_phase, failed):
        reached = (terminal_phase >= .99) & ~failed
        self.phases[ids] = (self.phases[ids]+torch.where(reached, -self.phase_step, self.phase_step)).clamp(0, .99)
        self.advanced += int(reached.sum())
        self.retreated += int((~reached).sum())
        self.completed += len(ids)
        self.seen[ids] = True
        return reached

    def report(self):
        minimum, maximum = self.phases.min().item(), self.phases.max().item()
        promoted = minimum < self.best-1e-6
        self.best = min(self.best, minimum)
        result = dict(curriculum_success_rate=self.advanced/self.completed if self.completed else None,
                      curriculum_episodes=self.completed, curriculum_coverage=self.seen.float().mean().item(),
                      curriculum_promoted=promoted, curriculum_phase_min=minimum,
                      curriculum_phase_max=maximum, curriculum_advanced=self.advanced,
                      curriculum_retreated=self.retreated,
                      curriculum_phase_histogram=torch.histc(self.phases, bins=20, min=0, max=1).long().tolist())
        self.advanced = self.retreated = self.completed = 0
        self.seen.zero_()
        return result
