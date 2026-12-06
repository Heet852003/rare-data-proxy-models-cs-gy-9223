"""Samplers that choose which training rows to send to the labeler.

Interface: experiments/sampling_interface.md
"""
from src.sampling.cluster_bandit import ClusterBanditSampler
from src.sampling.loop import SamplingRun, run_sampling
from src.sampling.random import RandomSampler
from src.sampling.uncertainty import UncertaintySampler

SAMPLERS = {
    RandomSampler.name: RandomSampler,
    UncertaintySampler.name: UncertaintySampler,
    ClusterBanditSampler.name: ClusterBanditSampler,
}


def make_sampler(name, **settings):
    if name not in SAMPLERS:
        raise ValueError(f'Unknown sampler {name!r}; choose from {sorted(SAMPLERS)}')
    return SAMPLERS[name](**settings)


__all__ = ['ClusterBanditSampler', 'RandomSampler', 'SAMPLERS', 'SamplingRun',
           'UncertaintySampler', 'make_sampler', 'run_sampling']
