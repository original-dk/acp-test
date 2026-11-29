"""Replay the first rejected PPO update from recorded tensors, without Genesis."""
import argparse
import json

import torch

from acp_stairs.rsl_update import RslPPOUpdater


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    args = parser.parse_args()
    saved = torch.load(args.bundle, map_location="cpu", weights_only=False)
    device = saved["config"]["device"]
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    torch.set_num_threads(saved["config"].get("num_threads", 2))
    updater = RslPPOUpdater(saved["config"], saved["num_envs"], device)
    updater.algorithm.load(saved["before"], load_cfg=None, strict=True)
    storage = updater.algorithm.storage
    storage.observations.copy_(saved["observations"].to(device))
    for name, value in saved["buffers"].items():
        getattr(storage, name).copy_(value.to(device))
    storage.distribution_params = tuple(p.to(device) for p in saved["distribution_params"])
    storage.step = storage.num_transitions_per_env
    torch.set_rng_state(saved["torch_rng"])
    if device.startswith("cuda") and saved["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
    result = updater.update(tuple(x.to(device) for x in saved["final_state"]))
    print(json.dumps(dict(recorded_attempted_kl=saved["attempted_kl"], replay_device=device, replay=result), indent=2))


if __name__ == "__main__":
    main()
